#!/usr/bin/env python3
"""Phase 1 (GPU 0, mlip):
  1A. Score VespaG v2 + ThermoMPNN-2025-ens3 on the 189 unique enzymes in orbqm_5mod_pairs.jsonl
      and build Pareto-Gated 5-modality preference pairs (orbqm_5mod_pairs_pareto.jsonl) so QM winners
      never collapse evolutionary conservation or folding stability!
  1B. Train V2.3-EvoRL-v2 (800 steps) with BOTH diagnosed fixes applied:
        - Fix 1: ThermoMPNN-2025 Hinge operates on total mutated-site sum(-ddG) centered at group median
                 (floor=-2.0 kcal/mol, scale=3.0, min_gate=0.25) so stability gating genuinely fires (~20-30%)!
        - Fix 2: Clean Plan A SFT replay balanced to 0.25 (preserves NonEnz-60 without diluting metal/covalent sites).
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
]

import precompute_evorl_600_5mod as pre
from train_v23_evorl_online_modeb import (
    DEVICE,
    GENERAL_MMAP,
    GROUP_SIZE,
    OnlineModeBScorer,
    V23_PROTO,
    V23_WEIGHTS,
    W_ESM3,
    W_PROSST,
    W_VESPAG,
    general_sft_step,
    rank_percentiles_np,
    sha256_file,
    thermal_guard,
)
from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.grpo import GRPOConfig, grpo_loss_for_group, prepare_policy_for_grpo
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool

A2I = {a: i for i, a in enumerate(AA)}
QM_PAIRS_IN = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/orbqm_5mod_pairs.jsonl")
FUSION_ROOT = Path("/data_raid2/lyzhao/v23_evoqm_fusion_20261205")
QM_CACHE_DIR = FUSION_ROOT / "qm_pair_evo_cache"
PARETO_PAIRS_OUT = FUSION_ROOT / "orbqm_5mod_pairs_pareto.jsonl"
PARETO_SUMMARY_OUT = FUSION_ROOT / "pareto_gating_summary.json"

EVO_POOL_FILE = Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205/pool_600.jsonl")
EVO_CACHE_DIR = Path("/data_raid2/lyzhao/v23_evorl_nextgen_20261205/cache_600")
EVORL_V2_DIR = FUSION_ROOT / "evorl_v2_800"


def build_pareto_gated_pairs():
    t0 = time.monotonic()
    QM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(ln) for ln in QM_PAIRS_IN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    uniq = {}
    for p in pairs:
        if p["key"] not in uniq:
            rec = load_record(Path(p["npz_path"]))
            wt_seq = "".join(AA[int(x)] if 0 <= int(x) < 20 else "A" for x in rec["S"])
            uniq[p["key"]] = {"key": p["key"], "npz_path": p["npz_path"], "sequence": wt_seq}
    items = list(uniq.values())
    print(f"[ParetoGate] Computing VespaG v2 + ThermoMPNN-2025 for {len(items)} unique OrbQM enzymes...", flush=True)

    pre.CACHE_DIR = QM_CACHE_DIR
    pre.precompute_vespag(items)
    pre.precompute_thermompnn25(items)

    kept = []
    mod_before, mod_after = {}, {}
    for p in pairs:
        m = p.get("modality", "unk")
        mod_before[m] = mod_before.get(m, 0) + 1
        key = p["key"]
        wt_seq = uniq[key]["sequence"]
        wt_np = np.array([A2I[c] for c in wt_seq], dtype=np.int64)
        w_np = np.array([A2I.get(c, 0) for c in p["winner_seq"]], dtype=np.int64)
        l_np = np.array([A2I.get(c, 0) for c in p["loser_seq"]], dtype=np.int64)
        L = len(wt_np)
        if len(w_np) != L or len(l_np) != L:
            continue
        pkt = [int(x) for x in p["shell_positions"] if 0 <= int(x) < L]
        if not pkt:
            continue
        with np.load(QM_CACHE_DIR / f"{key}.npz") as z:
            vg = z["vespag_v2"].astype(np.float32)
            th = z["thermompnn25"].astype(np.float32)

        vg_w = float(vg[pkt, w_np[pkt]].mean())
        vg_l = float(vg[pkt, l_np[pkt]].mean())
        th_w = float(th[pkt, w_np[pkt]].sum())  # pocket sum(-ddG)
        th_l = float(th[pkt, l_np[pkt]].sum())

        # Pareto Gate: QM advantage >= 2.0 kcal/mol AND pocket ThermoMPNN & VespaG do not collapse!
        dvg = vg_w - vg_l
        dth = th_w - th_l
        if float(p["dG_gain"]) >= 2.0 and dth >= -1.5 and dvg >= -0.25:
            p_out = {**p, "pocket_dvg": round(dvg, 4), "pocket_dth_sum": round(dth, 3)}
            kept.append(p_out)
            mod_after[m] = mod_after.get(m, 0) + 1

    PARETO_PAIRS_OUT.write_text("\n".join(json.dumps(x) for x in kept) + "\n", encoding="utf-8")
    summary = {
        "n_input_pairs": len(pairs),
        "n_pareto_kept": len(kept),
        "keep_rate_pct": round(len(kept) / max(len(pairs), 1) * 100, 2),
        "by_modality_before": mod_before,
        "by_modality_after": mod_after,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    PARETO_SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ParetoGate] Kept {len(kept)}/{len(pairs)} ({summary['keep_rate_pct']}%) conflict-free pairs in {summary['elapsed_s']}s | {mod_after}", flush=True)


def train_evorl_v2(
    out_dir: Path,
    init_ckpt: Path,
    ref_ckpt: Path,
    total_steps: int = 800,
    lr: float = 1.0e-5,
    kl_beta: float = 0.05,
    sft_weight: float = 0.25,
    hinge_floor: float = -2.0,
    hinge_scale: float = 3.0,
    hinge_min: float = 0.25,
    seed: int = 20261206,
    online_scorer=None,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = [json.loads(ln) for ln in EVO_POOL_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ready = []
    for it in pool:
        cp = EVO_CACHE_DIR / f"{it['key']}.npz"
        if cp.is_file():
            with np.load(cp) as z:
                if {"vespag_v2", "prosst_ss", "esm3_st", "thermompnn25"}.issubset(set(z.files)):
                    ready.append(it)
    assert len(ready) >= 100

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    policy = build_from_protocol(proto).to(DEVICE)
    sd_init = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    policy.load_state_dict(sd_init.get("model_state_dict", sd_init), strict=True)

    ref_model = build_from_protocol(proto).to(DEVICE)
    sd_ref = torch.load(ref_ckpt, map_location="cpu", weights_only=True)
    ref_model.load_state_dict(sd_ref.get("model_state_dict", sd_ref), strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    if online_scorer is None:
        online_scorer = OnlineModeBScorer(DEVICE)
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")

    grad_accum = 8
    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = total_steps // grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    cfg = GRPOConfig(
        group_size=GROUP_SIZE, clip_eps=0.2, kl_beta=kl_beta, sft_anchor_weight=0.0,
        v2_rounds=4, v2_refine_rounds=1, v2_remask_frac=0.20, v2_shell_bonus=-0.15, eval_mask_fraction=0.5,
    )

    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "sft": [], "vg": [], "pr": [], "e3": [], "gate": [], "gate_active": []}

    for step in range(1, total_steps + 1):
        if step % 50 == 1:
            thermal_guard(0, 78, 68)
        it = ready[rng.randrange(len(ready))]
        rec = load_record(Path(it["npz_path"]))
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        mask = feat["mask"]
        valid = feat["mask"].bool() & feat["chain_mask"].bool()
        wt_S = feat["S"][0]
        L = int(wt_S.shape[0])

        ca = feat["X"][0, :, 1, :].detach().cpu().numpy()
        Y = feat["Y"][0].detach().cpu().numpy()
        Y_m = feat["Y_m"][0].detach().cpu().numpy()
        if Y.ndim == 3:
            d_lig = (np.linalg.norm(ca[:, None, :] - Y, axis=-1) + (1.0 - Y_m) * 1e6).min(axis=-1)
        else:
            lig = Y[Y_m > 0.5]
            d_lig = np.linalg.norm(ca[:, None, :] - lig[None, :, :], axis=-1).min(axis=-1) if len(lig) > 0 else np.full(L, 99.0)
        pkt_bool = (d_lig <= 7.5) & (mask[0].cpu().numpy() > 0.5)
        if pkt_bool.sum() < 4:
            pkt_bool = np.ones(L, dtype=bool)

        with np.load(EVO_CACHE_DIR / f"{it['key']}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)
            th_tab = z["thermompnn25"].astype(np.float32)
            prosst_ss = z["prosst_ss"]
            esm3_st = z["esm3_st"]

        policy.eval()
        with torch.no_grad():
            enc_pol = policy.encode(feat)
            cands = policy.sample_v2(
                enc_pol, mask, valid,
                samples=GROUP_SIZE, inside=0.28, outside=0.38,
                rounds=cfg.v2_rounds, refine_rounds=cfg.v2_refine_rounds,
                remask_frac=cfg.v2_remask_frac, shell_bonus=cfg.v2_shell_bonus,
                seed=seed + step,
            )

        cands_np = cands.clamp(0, 19).cpu().numpy()
        pos_arange = np.arange(L)
        pos_w = np.where(pkt_bool, 2.0, 1.0)
        pos_w = pos_w / pos_w.sum()
        vg_scores = np.array([float((vg_tab[pos_arange, cands_np[g]] * pos_w).sum()) for g in range(GROUP_SIZE)])

        # FIX 1: Sum(-ddG) across mutated sites centered at group median -> ThermoMPNN hinge ACTUALLY FIRES!
        wt_np = wt_S.clamp(0, 19).cpu().numpy()
        th_sum = np.array([
            float(th_tab[cands_np[g] != wt_np, cands_np[g][cands_np[g] != wt_np]].sum())
            if (cands_np[g] != wt_np).any() else 0.0
            for g in range(GROUP_SIZE)
        ], dtype=np.float64)
        th_rel = th_sum - float(np.median(th_sum))
        gates = np.maximum(hinge_min, np.exp(-np.maximum(0.0, hinge_floor - th_rel) / hinge_scale))

        pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)
        r_fit = (
            W_VESPAG * rank_percentiles_np(vg_scores)
            + W_PROSST * rank_percentiles_np(pr_scores)
            + W_ESM3 * rank_percentiles_np(e3_scores)
        )
        rewards = (r_fit * gates).astype(np.float32)

        loss_rl, grpo_stats = grpo_loss_for_group(policy, ref_model, feat, wt_S, valid[0], cands, rewards, cfg, generator=gen)
        loss_sft = general_sft_step(policy, general_pool, rng, gen)
        total_loss = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)
        (total_loss / grad_accum).backward()

        recent["kl"].append(float(grpo_stats.get("kl_k3", 0.0)))
        recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
        recent["vg"].append(float(vg_scores.mean()))
        recent["pr"].append(float(pr_scores.mean()))
        recent["e3"].append(float(e3_scores.mean()))
        recent["gate"].append(float(gates.mean()))
        recent["gate_active"].append(float((gates < 0.999).mean()))

        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 100 == 0 or step == total_steps:
            print(
                f"  [{out_dir.name} step {step:4d}/{total_steps} upd={updates:3d}] "
                f"kl={np.mean(recent['kl'][-50:]):.5f} sft={np.mean(recent['sft'][-50:]):.3f} "
                f"vg={np.mean(recent['vg'][-50:]):.2f} pr={np.mean(recent['pr'][-50:]):.2f} e3={np.mean(recent['e3'][-50:]):.2f} "
                f"gate={np.mean(recent['gate'][-50:]):.3f} (active={np.mean(recent['gate_active'][-50:])*100:.1f}%) ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
        if step % 400 == 0 or step == total_steps:
            torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, out_dir / f"step{step}.pt")

    last_ckpt = out_dir / "last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)
    # Bitwise verify frozen encoder vs V2.3-200k
    base_sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    enc_unchanged = all(torch.equal(policy.state_dict()[k].cpu(), base_sd[k].cpu()) for k in base_sd if k.startswith("ligandmpnn."))
    assert enc_unchanged, "FATAL: encoder modified!"
    meta = {
        "init_ckpt": str(init_ckpt), "ref_ckpt": str(ref_ckpt), "last_ckpt": str(last_ckpt),
        "total_steps": total_steps, "updates": updates, "kl_beta": kl_beta, "sft_weight": sft_weight,
        "hinge": {"mode": "sum_nddg_rel_median", "floor": hinge_floor, "scale": hinge_scale, "min_gate": hinge_min},
        "gate_active_frac": round(float(np.mean(recent["gate_active"])), 4),
        "encoder_bitwise_unchanged": enc_unchanged, "sha256": sha256_file(last_ckpt),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE {out_dir.name}: {last_ckpt} (enc_unchanged={enc_unchanged}, gate_active={meta['gate_active_frac']*100:.1f}%, {meta['elapsed_s']}s)", flush=True)
    return online_scorer


def main():
    FUSION_ROOT.mkdir(parents=True, exist_ok=True)
    build_pareto_gated_pairs()
    train_evorl_v2(
        out_dir=EVORL_V2_DIR,
        init_ckpt=V23_WEIGHTS,
        ref_ckpt=V23_WEIGHTS,
        total_steps=800,
        lr=1.0e-5,
        kl_beta=0.05,
        sft_weight=0.25,
        hinge_floor=-2.0,
        hinge_scale=3.0,
        hinge_min=0.25,
        seed=20261206,
    )


if __name__ == "__main__":
    main()
