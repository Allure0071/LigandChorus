#!/usr/bin/env python3
"""Phase 2 (GPU 0, mlip): Train M3 (Seq-B), M4 (Alt Co-Train), M5 (Pareto-Spatial Co-Train),
and M6 (PCGrad Conflict-Free Gradient Surgery Co-Train) while keeping OnlineModeBScorer resident in GPU 0 VRAM!
"""

import copy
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
    "/data_raid2/lyzhao/v23_evoqm_fusion_20261205",
]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.grpo import GRPOConfig, grpo_loss_for_group, prepare_policy_for_grpo
from phase1_gpu0_pareto_and_evorl_v2 import (
    EVO_CACHE_DIR,
    EVO_POOL_FILE,
    FUSION_ROOT,
    PARETO_PAIRS_OUT,
    QM_PAIRS_IN,
    train_evorl_v2,
)
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train_v23 import MmapPool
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

AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}
ORBQM_CKPT = Path("/data_raid2/lyzhao/v23_orbqm_5mod_20261205/dpo_model/v23_orbqm_dpo_last.pt")


def build_qm_enc_cache(policy, pairs):
    cache = {}
    uniq = {p["key"]: p["npz_path"] for p in pairs}
    with torch.inference_mode():
        for key, npz_p in uniq.items():
            rec = load_record(Path(npz_p))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            static_enc = policy.encode_static(feat)
            cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "mask": feat["mask"].detach().cpu(),
                "valid": (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu(),
            }
    return cache


def compute_qm_dpo_loss(policy, ref_model, row, enc_cache, gen, *, pocket_only: bool, beta: float = 2.0, kl_weight: float = 0.20):
    ce = enc_cache[row["key"]]
    static_enc = tuple(t.to(DEVICE) for t in ce["static_enc"])
    mask = ce["mask"].to(DEVICE)
    valid = ce["valid"].to(DEVICE)

    y_w = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row["winner_seq"]]], dtype=torch.long, device=DEVICE)
    y_l = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row["loser_seq"]]], dtype=torch.long, device=DEVICE)
    diff_mask = valid & (y_w != y_l)
    if pocket_only:
        L = int(valid.shape[-1])
        pkt_mask = torch.zeros_like(valid)
        for p in row["shell_positions"]:
            if 0 <= int(p) < L:
                pkt_mask[0, int(p)] = True
        pkt_diff = diff_mask & pkt_mask
        if bool(pkt_diff.any()):
            diff_mask = pkt_diff
    if not bool(diff_mask.any()):
        return None

    t_frac = 0.85 * float(torch.rand((), device=DEVICE, generator=gen).item())
    u = torch.rand(valid.shape, device=DEVICE, generator=gen)
    keep = valid & (~diff_mask) & (u < t_frac)
    masked = valid & (~keep)
    noisy = y_w.masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        ref_logits = ref_model.decode(ref_model.apply_vcb(static_enc), mask, noisy, clock)[:, :, :20].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_prob = ref_logp.exp()

    pol_logits = policy.decode(policy.apply_vcb(static_enc), mask, noisy, clock)[:, :, :20].float()
    pol_logp = F.log_softmax(pol_logits, dim=-1)

    pol_w = pol_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    pol_l = pol_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_w = ref_logp.gather(-1, y_w.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_l = ref_logp.gather(-1, y_l.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]

    delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
    w_margin = min(max(float(row["dG_gain"]) / 20.0, 0.5), 2.0)
    loss_dpo = w_margin * (-F.logsigmoid(beta * delta))
    loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()
    return loss_dpo + kl_weight * loss_kl


def train_cotrain(
    out_dir: Path,
    pairs_file: Path,
    online_scorer: OnlineModeBScorer,
    ready_evo: list,
    general_pool: MmapPool,
    *,
    pocket_only_qm: bool,
    use_pcgrad: bool,
    lambda_qm: float,
    total_steps: int = 800,
    lr: float = 1.0e-5,
    kl_beta: float = 0.05,
    sft_weight: float = 0.25,
    seed: int = 20261206,
):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(ln) for ln in pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pairs) >= 50

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    policy = build_from_protocol(proto).to(DEVICE)
    base_sd = torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True)
    policy.load_state_dict(base_sd, strict=True)
    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    qm_enc_cache = build_qm_enc_cache(policy, pairs)
    grad_accum = 8
    trainable = list(policy.decoder_parameters())
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    planned_updates = total_steps // grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=lr * 0.1)

    cfg = GRPOConfig(
        group_size=GROUP_SIZE, clip_eps=0.2, kl_beta=kl_beta, sft_anchor_weight=0.0,
        v2_rounds=4, v2_refine_rounds=1, v2_remask_frac=0.20, v2_shell_bonus=-0.15, eval_mask_fraction=0.5,
    )

    hinge_floor, hinge_scale, hinge_min = -2.0, 3.0, 0.25
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "dpo": [], "sft": [], "gate_act": [], "cos": [], "conflict": []}

    # For PCGrad: maintain separate accumulated gradient buffers for Evo(+SFT) vs QM-DPO
    g_evo_buf = [torch.zeros_like(p) for p in trainable] if use_pcgrad else None
    g_qm_buf = [torch.zeros_like(p) for p in trainable] if use_pcgrad else None

    for step in range(1, total_steps + 1):
        if step % 50 == 1:
            thermal_guard(0, 78, 68)

        # ---- Branch A: Online Mode-B 4-Judge EvoRL + Fixed ThermoMPNN sum(-ddG) Hinge + Plan A SFT ----
        it = ready_evo[rng.randrange(len(ready_evo))]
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
        # Spatial decoupling: if pocket_only_qm, EvoRL gives uniform weight (scaffold+full chain), else 2x pocket
        pos_w = np.ones(L, dtype=np.float64) if pocket_only_qm else np.where(pkt_bool, 2.0, 1.0)
        pos_w = pos_w / pos_w.sum()
        vg_scores = np.array([float((vg_tab[pos_arange, cands_np[g]] * pos_w).sum()) for g in range(GROUP_SIZE)])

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
        loss_evo_tot = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)

        if use_pcgrad:
            optimizer.zero_grad(set_to_none=True)
            (loss_evo_tot / grad_accum).backward()
            for buf, p in zip(g_evo_buf, trainable):
                if p.grad is not None:
                    buf.add_(p.grad)
        else:
            (loss_evo_tot / grad_accum).backward()

        recent["kl"].append(float(grpo_stats.get("kl_k3", 0.0)))
        recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
        recent["gate_act"].append(float((gates < 0.999).mean()))

        # ---- Branch B: Interleaved 5-Modality OrbQM-DPO every 2 RL steps ----
        if step % 2 == 0:
            policy.eval()
            row = pairs[rng.randrange(len(pairs))]
            loss_qm = compute_qm_dpo_loss(policy, ref_model, row, qm_enc_cache, gen, pocket_only=pocket_only_qm)
            if loss_qm is not None:
                recent["dpo"].append(float(loss_qm.item()))
                scaled_qm = (lambda_qm * loss_qm) / (grad_accum // 2)
                if use_pcgrad:
                    optimizer.zero_grad(set_to_none=True)
                    scaled_qm.backward()
                    for buf, p in zip(g_qm_buf, trainable):
                        if p.grad is not None:
                            buf.add_(p.grad)
                else:
                    scaled_qm.backward()

        # ---- Optimizer Update (with PCGrad Gradient Surgery when enabled!) ----
        if step % grad_accum == 0:
            if use_pcgrad:
                dot = sum(float((ge * gq).sum().item()) for ge, gq in zip(g_evo_buf, g_qm_buf))
                ne2 = sum(float((ge * ge).sum().item()) for ge in g_evo_buf) + 1e-12
                nq2 = sum(float((gq * gq).sum().item()) for gq in g_qm_buf) + 1e-12
                cos_val = dot / ((ne2 * nq2) ** 0.5)
                recent["cos"].append(cos_val)
                conflict = dot < 0.0
                recent["conflict"].append(1.0 if conflict else 0.0)
                c_e = (dot / nq2) if conflict else 0.0
                c_q = (dot / ne2) if conflict else 0.0
                for p, ge, gq in zip(trainable, g_evo_buf, g_qm_buf):
                    # Symmetric PCGrad projection removes opposite-sign conflict while keeping aligned directions
                    p.grad = (ge - c_e * gq) + (gq - c_q * ge)
                    ge.zero_()
                    gq.zero_()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 100 == 0 or step == total_steps:
            pc_str = f" cos={np.mean(recent['cos'][-20:]):+.3f} confl={np.mean(recent['conflict'][-20:])*100:.0f}%" if (use_pcgrad and recent["cos"]) else ""
            dpo_m = np.mean(recent["dpo"][-25:]) if recent["dpo"] else 0.0
            print(
                f"  [{out_dir.name} step {step:4d}/{total_steps} upd={updates:3d}] "
                f"kl={np.mean(recent['kl'][-50:]):.5f} dpo={dpo_m:.4f} sft={np.mean(recent['sft'][-50:]):.3f} "
                f"gate_act={np.mean(recent['gate_act'][-50:])*100:.1f}%{pc_str} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    last_ckpt = out_dir / "last.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, last_ckpt)
    enc_unchanged = all(torch.equal(policy.state_dict()[k].cpu(), base_sd[k].cpu()) for k in base_sd if k.startswith("ligandmpnn."))
    assert enc_unchanged, "FATAL: encoder modified!"
    meta = {
        "method": out_dir.name, "pairs_file": str(pairs_file), "n_pairs": len(pairs),
        "pocket_only_qm": pocket_only_qm, "use_pcgrad": use_pcgrad, "lambda_qm": lambda_qm,
        "total_steps": total_steps, "updates": updates, "kl_beta": kl_beta, "sft_weight": sft_weight,
        "gate_active_frac": round(float(np.mean(recent["gate_act"])), 4),
        "pcgrad_mean_cos": round(float(np.mean(recent["cos"])), 4) if recent["cos"] else None,
        "pcgrad_conflict_rate": round(float(np.mean(recent["conflict"])), 4) if recent["conflict"] else None,
        "encoder_bitwise_unchanged": enc_unchanged, "sha256": sha256_file(last_ckpt),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE {out_dir.name}: {last_ckpt} (enc_unchanged={enc_unchanged}, {meta['elapsed_s']}s)", flush=True)


def main():
    t_all = time.monotonic()
    online_scorer = OnlineModeBScorer(DEVICE)
    pool = [json.loads(ln) for ln in EVO_POOL_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ready_evo = []
    for it in pool:
        cp = EVO_CACHE_DIR / f"{it['key']}.npz"
        if cp.is_file():
            with np.load(cp) as z:
                if {"vespag_v2", "prosst_ss", "esm3_st", "thermompnn25"}.issubset(set(z.files)):
                    ready_evo.append(it)
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    print(f"[Phase2-GPU0] Ready evo={len(ready_evo)}, PlanA={len(general_pool)}", flush=True)

    # M3: Seq-B (OrbQM-DPO -> Constrained EvoRL-v2, KL anchored to OrbQM-DPO)
    train_evorl_v2(
        out_dir=FUSION_ROOT / "m3_seqB_qm2evo",
        init_ckpt=ORBQM_CKPT,
        ref_ckpt=ORBQM_CKPT,
        total_steps=600,
        lr=8.0e-6,
        kl_beta=0.08,
        sft_weight=0.25,
        hinge_floor=-2.0,
        hinge_scale=3.0,
        hinge_min=0.25,
        seed=20261207,
        online_scorer=online_scorer,
    )

    # M4: Alternating Co-Train (Loss-Level Joint, full diff_mask, all 850 pairs)
    train_cotrain(
        out_dir=FUSION_ROOT / "m4_cotrain_alt",
        pairs_file=QM_PAIRS_IN,
        online_scorer=online_scorer,
        ready_evo=ready_evo,
        general_pool=general_pool,
        pocket_only_qm=False,
        use_pcgrad=False,
        lambda_qm=0.60,
        total_steps=800,
        seed=20261208,
    )

    # M5: Pareto-Spatial Co-Train (Pareto-Gated pairs + Pocket-Only diff_mask + Scaffold-Balanced EvoRL)
    train_cotrain(
        out_dir=FUSION_ROOT / "m5_cotrain_pareto_spatial",
        pairs_file=PARETO_PAIRS_OUT,
        online_scorer=online_scorer,
        ready_evo=ready_evo,
        general_pool=general_pool,
        pocket_only_qm=True,
        use_pcgrad=False,
        lambda_qm=0.80,
        total_steps=800,
        seed=20261209,
    )

    # M6: PCGrad Deep Gradient-Surgery Co-Train (Pareto-Gated + Pocket-Only + Exact PCGrad conflict projection!)
    train_cotrain(
        out_dir=FUSION_ROOT / "m6_cotrain_pcgrad",
        pairs_file=PARETO_PAIRS_OUT,
        online_scorer=online_scorer,
        ready_evo=ready_evo,
        general_pool=general_pool,
        pocket_only_qm=True,
        use_pcgrad=True,
        lambda_qm=0.80,
        total_steps=800,
        seed=20261210,
    )
    print(f"ALL M3/M4/M5/M6 DONE in {time.monotonic()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
