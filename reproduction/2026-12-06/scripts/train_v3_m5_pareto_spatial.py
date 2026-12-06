#!/usr/bin/env python3
"""V3 Stage 2 + M5 (Pareto-Gated Spatial-Decoupled Co-Train) Post-Training Script.

Adapts the winning M5 Pareto-Spatial Co-Train architecture to LigandChorus V3 Stage 2
(Frozen native ctx=25 LigandMPNN encoder + 192d x 6L Parallel Decoder + Zero-Init Shell-Gated
48-Atom CatalyticShellAdapter):
  - Data Layer: 796 Pareto-gated conflict-free 5-modality OrbMol+ALPB preference pairs
    (dG_gain >= 2.0 kcal/mol, pocket dThermoMPNN_sum >= -1.5, pocket dVespaG >= -0.25).
  - Spatial Decoupling:
      * Active Pocket (pocket_diff_mask on shell_positions): interleaved 5-modality OrbQM-DPO
        (lambda_qm=0.80 every 2 RL steps, driving CatalyticShellAdapter + pocket decoder weights).
      * Full Chain / Scaffold: real-time Online Mode-B 4-Judge EvoRL
        (0.35 VespaG v2 + 0.50 ProSST-2048 3D + 0.15 ESM3-open 1.4B 3D)
        x active ThermoMPNN-2025-ens3 sum(-ddG) stability hinge (floor=-2.0, scale=3.0, min=0.25)
        + 0.25 Clean Plan A mmap SFT replay + Schulman k3 KL anchor to V3 Stage 2 reference.
  - Differential Learning Rates matching Stage 2 modularity:
      lr_adapter = 2.5e-5 (306k shell-only params), lr_dec = 6.0e-6 (3.99M 192d x 6L decoder).
  - Official LigandMPNN encoder stays 100% bitwise frozen (asserted at completion).
"""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["HF_HUB_OFFLINE"] = "1"

sys.path[:0] = [
    "/data_raid2/lyzhao/projects/LigandChorus",
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
    "/data_raid2/lyzhao/v23_evoqm_fusion_20261205",
]

from ligandchorus.benchmark import AA
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.grpo import GRPOConfig, grpo_loss_for_group, prepare_policy_for_grpo
from phase1_gpu0_pareto_and_evorl_v2 import EVO_CACHE_DIR, EVO_POOL_FILE, PARETO_PAIRS_OUT
from reproduction.v2_enzyme.train_v23 import MmapPool
from train_v23_evorl_online_modeb import (
    DEVICE,
    GENERAL_MMAP,
    GROUP_SIZE,
    OnlineModeBScorer,
    W_ESM3,
    W_PROSST,
    W_VESPAG,
    rank_percentiles_np,
    sha256_file,
    thermal_guard,
)
from v3_stage1_model import LigandChorusV3Base, build_v3_stage1_model
from v3_stage2_model import CatalyticShellAdapter, encode_stage2, extract_48_ligand_context

AA_TO_IDX = {ch: i for i, ch in enumerate(AA)}
ENCODER_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
DEFAULT_STAGE2_CKPT = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L/stage2_last.pt")
DEFAULT_STAGE2_CALIB = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L/stage2_calibration.json")
DEFAULT_OUT_DIR = Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_stage2_m5_pareto_spatial")


def extract_ctx48_from_rec(rec, X_backbone: torch.Tensor, device: torch.device):
    Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=device)
    Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=device)
    if "Y_m" in rec:
        ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=device) > 0.5
        Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
    return extract_48_ligand_context(X_backbone, Y_g, Yt_g)


class V3Stage2PolicyWrapper(nn.Module):
    """Duck-typed wrapper exposing (LigandChorusV3Base + CatalyticShellAdapter) to GRPO & DPO."""

    def __init__(self, base: LigandChorusV3Base, adapter: CatalyticShellAdapter):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.mask_token = base.mask_token

    @property
    def ligandmpnn(self):
        return self.base.ligandmpnn

    def encode_static(self, feature_dict):
        return self.base.encode_static(feature_dict)

    def encode_from_static(self, static_enc, X: torch.Tensor, ctx48):
        return encode_stage2(self.base, self.adapter, static_enc, X, ctx48)

    def encode(self, feature_dict):
        st = self.base.encode_static(feature_dict)
        return encode_stage2(self.base, self.adapter, st, feature_dict["X"], feature_dict["_ctx48"])

    def decode(self, encoded, mask, noisy_sequence, t):
        return self.base.decode(encoded, mask, noisy_sequence, t)

    def sample_v2(self, *args, **kwargs):
        return self.base.sample_v2(*args, **kwargs)


def load_v3_stage2_wrapper(stage2_ckpt: Path, device: torch.device) -> V3Stage2PolicyWrapper:
    base = build_v3_stage1_model(
        device,
        ENCODER_WEIGHTS,
        enc_dim=128,
        hidden_dim=192,
        num_decoder_layers=6,
        use_vcb=True,
        use_edge_update=True,
        decoder_dropout=0.0,
    )
    adapter = CatalyticShellAdapter(hidden_dim=192, n_heads=4).to(device)
    ck = torch.load(stage2_ckpt, map_location="cpu", weights_only=True)
    base.load_state_dict(ck["model"], strict=True)
    adapter.load_state_dict(ck["adapter"], strict=True)
    for p in base.ligandmpnn.parameters():
        p.requires_grad_(False)
    base.ligandmpnn.eval()
    return V3Stage2PolicyWrapper(base, adapter).to(device)


def build_qm_enc_cache_v3(policy: V3Stage2PolicyWrapper, pairs: list):
    cache = {}
    uniq = {p["key"]: p["npz_path"] for p in pairs}
    with torch.inference_mode():
        for key, npz_p in uniq.items():
            rec = load_record(Path(npz_p))
            feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
            static_enc = policy.encode_static(feat)
            ctx48 = extract_ctx48_from_rec(rec, feat["X"], DEVICE)
            cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "X": feat["X"].detach().cpu(),
                "ctx48": tuple(t.detach().cpu() for t in ctx48),
                "mask": feat["mask"].detach().cpu(),
                "valid": (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu(),
            }
    return cache


def compute_qm_dpo_loss_v3(
    policy: V3Stage2PolicyWrapper,
    ref_policy: V3Stage2PolicyWrapper,
    row: dict,
    enc_cache: dict,
    gen: torch.Generator,
    *,
    pocket_only: bool = True,
    beta: float = 2.0,
    kl_weight: float = 0.20,
):
    ce = enc_cache[row["key"]]
    static_enc = tuple(t.to(DEVICE) for t in ce["static_enc"])
    X = ce["X"].to(DEVICE)
    ctx48 = tuple(t.to(DEVICE) for t in ce["ctx48"])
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
        ref_enc = ref_policy.encode_from_static(static_enc, X, ctx48)
        ref_logits = ref_policy.decode(ref_enc, mask, noisy, clock)[:, :, :20].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_prob = ref_logp.exp()

    pol_enc = policy.encode_from_static(static_enc, X, ctx48)
    pol_logits = policy.decode(pol_enc, mask, noisy, clock)[:, :, :20].float()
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


def general_sft_step_v3(policy: V3Stage2PolicyWrapper, general_pool: MmapPool, rng: random.Random, gen: torch.Generator):
    idx = rng.randrange(len(general_pool))
    feat, lm, _ = general_pool.fetch_on_device(idx, DEVICE)
    raw_i = general_pool.indices[idx]
    a0, a1 = int(general_pool.offsets[raw_i, 1]), int(general_pool.offsets[raw_i + 1, 1])
    Y_g = torch.from_numpy(np.array(general_pool.Y[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    Yt_g = torch.from_numpy(np.array(general_pool.Yt[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.long)
    ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)

    mask = feat["mask"]
    valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
    if not bool(valid.any()):
        return None
    with torch.no_grad():
        static_enc = policy.encode_static(feat)
    t_frac = 0.85 * float(torch.rand((), device=DEVICE, generator=gen).item())
    u = torch.rand(valid.shape, device=DEVICE, generator=gen)
    keep = valid & (u < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None
    noisy = feat["S"].masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
    enc = policy.encode_from_static(static_enc, feat["X"], ctx48)
    logits = policy.decode(enc, mask, noisy, clock)[:, :, :20].float()
    return F.cross_entropy(logits[masked], feat["S"][masked], label_smoothing=0.05)


def resolve_rollout_temps(calib_path: Path, inside_arg: float | None, outside_arg: float | None):
    if inside_arg is not None and outside_arg is not None:
        return inside_arg, outside_arg
    if calib_path.is_file():
        cal = json.loads(calib_path.read_text(encoding="utf-8"))
        sel = cal.get("mode_8p2", {}).get("selected") or cal.get("mode_3p1", {}).get("selected")
        if sel:
            # Slightly warmer (+0.04) than deterministic eval temp for healthy GRPO group diversity
            return round(float(sel["inside"]) + 0.04, 3), round(float(sel["outside"]) + 0.04, 3)
    return 0.24, 0.36


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-ckpt", type=Path, default=DEFAULT_STAGE2_CKPT)
    ap.add_argument("--stage2-calib", type=Path, default=DEFAULT_STAGE2_CALIB)
    ap.add_argument("--pairs-file", type=Path, default=PARETO_PAIRS_OUT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--total-steps", type=int, default=800)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-adapter", type=float, default=2.5e-5)
    ap.add_argument("--lr-dec", type=float, default=6.0e-6)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--lambda-qm", type=float, default=0.80)
    ap.add_argument("--sft-weight", type=float, default=0.25)
    ap.add_argument("--rollout-inside", type=float, default=None)
    ap.add_argument("--rollout-outside", type=float, default=None)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.total_steps = 8
        args.grad_accum = 4

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert args.stage2_ckpt.is_file(), f"Missing Stage-2 checkpoint: {args.stage2_ckpt}"

    pairs = [json.loads(ln) for ln in args.pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.smoke:
        pairs = pairs[:12]
    assert len(pairs) >= 4

    pool = [json.loads(ln) for ln in EVO_POOL_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ready_evo = []
    for it in pool:
        cp = EVO_CACHE_DIR / f"{it['key']}.npz"
        if cp.is_file():
            with np.load(cp) as z:
                if {"vespag_v2", "prosst_ss", "esm3_st", "thermompnn25"}.issubset(set(z.files)):
                    ready_evo.append(it)
        if args.smoke and len(ready_evo) >= 12:
            break
    assert len(ready_evo) >= 4

    roll_in, roll_out = resolve_rollout_temps(args.stage2_calib, args.rollout_inside, args.rollout_outside)
    print(
        f"=== V3-Stage2 + M5 Pareto-Spatial Co-Train | ckpt={args.stage2_ckpt.name} "
        f"| evo={len(ready_evo)} pairs={len(pairs)} | steps={args.total_steps} accum={args.grad_accum} "
        f"| lr_ad={args.lr_adapter:.1e} lr_dec={args.lr_dec:.1e} roll_T={roll_in}/{roll_out} smoke={args.smoke} ===",
        flush=True,
    )

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)

    policy = load_v3_stage2_wrapper(args.stage2_ckpt, DEVICE)
    enc_snap = {k: v.detach().cpu().clone() for k, v in policy.base.ligandmpnn.state_dict().items()}
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    online_scorer = OnlineModeBScorer(DEVICE)
    general_pool = MmapPool(GENERAL_MMAP, max_release_date="2025-07-31")
    qm_enc_cache = build_qm_enc_cache_v3(policy, pairs)
    print(f"[Init] Cached {len(qm_enc_cache)} unique QM enzyme static+48ctx | PlanA={len(general_pool)}", flush=True)

    ad_params = [p for p in policy.adapter.parameters() if p.requires_grad]
    dec_params = list(policy.base.decoder_parameters())
    trainable = ad_params + dec_params
    optimizer = torch.optim.AdamW(
        [
            {"params": ad_params, "lr": args.lr_adapter, "weight_decay": 0.01},
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
        ]
    )
    planned_updates = max(1, args.total_steps // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=1e-7)

    cfg = GRPOConfig(
        group_size=GROUP_SIZE,
        clip_eps=0.2,
        kl_beta=args.kl_beta,
        sft_anchor_weight=0.0,
        v2_rounds=4,
        v2_refine_rounds=1,
        v2_remask_frac=0.20,
        v2_shell_bonus=-0.15,
        eval_mask_fraction=0.5,
    )

    hinge_floor, hinge_scale, hinge_min = -2.0, 3.0, 0.25
    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "dpo": [], "sft": [], "gate_act": []}
    init_ad_gate = float(policy.adapter.gate.detach().abs().mean().item())

    for step in range(1, args.total_steps + 1):
        if step % 50 == 1:
            thermal_guard(args.gpu_index, 78, 68)

        # ---- Branch A: Full-Chain Uniform-Weight Online Mode-B 4-Judge EvoRL + Plan A SFT ----
        it = ready_evo[rng.randrange(len(ready_evo))]
        rec = load_record(Path(it["npz_path"]))
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        feat["_ctx48"] = extract_ctx48_from_rec(rec, feat["X"], DEVICE)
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
                enc_pol,
                mask,
                valid,
                samples=GROUP_SIZE,
                inside=roll_in,
                outside=roll_out,
                rounds=cfg.v2_rounds,
                refine_rounds=cfg.v2_refine_rounds,
                remask_frac=cfg.v2_remask_frac,
                shell_bonus=cfg.v2_shell_bonus,
                seed=args.seed + step,
            )

        cands_np = cands.clamp(0, 19).cpu().numpy()
        pos_arange = np.arange(L)
        pos_w = np.ones(L, dtype=np.float64) / float(L)
        vg_scores = np.array([float((vg_tab[pos_arange, cands_np[g]] * pos_w).sum()) for g in range(GROUP_SIZE)])

        wt_np = wt_S.clamp(0, 19).cpu().numpy()
        th_sum = np.array(
            [
                float(th_tab[cands_np[g] != wt_np, cands_np[g][cands_np[g] != wt_np]].sum())
                if (cands_np[g] != wt_np).any()
                else 0.0
                for g in range(GROUP_SIZE)
            ],
            dtype=np.float64,
        )
        th_rel = th_sum - float(np.median(th_sum))
        gates = np.maximum(hinge_min, np.exp(-np.maximum(0.0, hinge_floor - th_rel) / hinge_scale))

        pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)
        r_fit = (
            W_VESPAG * rank_percentiles_np(vg_scores)
            + W_PROSST * rank_percentiles_np(pr_scores)
            + W_ESM3 * rank_percentiles_np(e3_scores)
        )
        rewards = (r_fit * gates).astype(np.float32)

        loss_rl, grpo_stats = grpo_loss_for_group(policy, ref_policy, feat, wt_S, valid[0], cands, rewards, cfg, generator=gen)
        loss_sft = general_sft_step_v3(policy, general_pool, rng, gen)
        loss_evo_tot = loss_rl + (args.sft_weight * loss_sft if loss_sft is not None else 0.0)
        (loss_evo_tot / args.grad_accum).backward()

        recent["kl"].append(float(grpo_stats.get("kl_k3", 0.0)))
        recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
        recent["gate_act"].append(float((gates < 0.999).mean()))

        # ---- Branch B: Pocket-Masked Pareto-Gated 5-Modality OrbQM-DPO every 2 RL steps ----
        if step % 2 == 0:
            policy.eval()
            row = pairs[rng.randrange(len(pairs))]
            loss_qm = compute_qm_dpo_loss_v3(policy, ref_policy, row, qm_enc_cache, gen, pocket_only=True)
            if loss_qm is not None:
                recent["dpo"].append(float(loss_qm.item()))
                ((args.lambda_qm * loss_qm) / max(1, args.grad_accum // 2)).backward()

        if step % args.grad_accum == 0:
            if args.smoke and updates == 0:
                ad_gn = float(sum(p.grad.pow(2).sum().item() for p in ad_params if p.grad is not None) ** 0.5)
                dec_gn = float(sum(p.grad.pow(2).sum().item() for p in dec_params if p.grad is not None) ** 0.5)
                assert ad_gn > 0.0 and dec_gn > 0.0 and np.isfinite(ad_gn) and np.isfinite(dec_gn), (
                    f"Invalid grad norm: ad={ad_gn}, dec={dec_gn}"
                )
                print(
                    f"  [SMOKE GRAD CHECK OK] ad_gn={ad_gn:.5f} dec_gn={dec_gn:.5f} "
                    f"VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                    flush=True,
                )
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 100 == 0 or step == args.total_steps or (args.smoke and step % 4 == 0):
            dpo_m = float(np.mean(recent["dpo"][-25:])) if recent["dpo"] else 0.0
            ad_g = float(policy.adapter.gate.detach().abs().mean().item())
            print(
                f"  [V3-M5 step {step:4d}/{args.total_steps} upd={updates:3d}] "
                f"kl={np.mean(recent['kl'][-50:]):.5f} dpo={dpo_m:.4f} sft={np.mean(recent['sft'][-50:]):.3f} "
                f"th_gate={np.mean(recent['gate_act'][-50:])*100:.1f}% ad_gate={ad_g:.4f} "
                f"VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in policy.base.ligandmpnn.state_dict().items())
    assert enc_unchanged, "FATAL: Official LigandMPNN encoder changed!"

    last_ckpt = out_dir / "v3_stage2_m5_last.pt"
    torch.save(
        {
            "model": {k: v.cpu() for k, v in policy.base.state_dict().items()},
            "adapter": {k: v.cpu() for k, v in policy.adapter.state_dict().items()},
        },
        last_ckpt,
    )
    meta = {
        "method": "v3_stage2_m5_pareto_spatial",
        "init_stage2_ckpt": str(args.stage2_ckpt),
        "init_stage2_sha256": sha256_file(args.stage2_ckpt),
        "pairs_file": str(args.pairs_file),
        "n_pairs": len(pairs),
        "n_evo_ready": len(ready_evo),
        "pocket_only_qm": True,
        "lambda_qm": args.lambda_qm,
        "total_steps": args.total_steps,
        "grad_accum": args.grad_accum,
        "updates": updates,
        "lr_adapter": args.lr_adapter,
        "lr_dec": args.lr_dec,
        "kl_beta": args.kl_beta,
        "sft_weight": args.sft_weight,
        "rollout_inside": roll_in,
        "rollout_outside": roll_out,
        "init_adapter_gate_abs_mean": round(init_ad_gate, 5),
        "final_adapter_gate_abs_mean": round(float(policy.adapter.gate.detach().abs().mean().item()), 5),
        "gate_active_frac": round(float(np.mean(recent["gate_act"])), 4),
        "mean_kl_k3": round(float(np.mean(recent["kl"])), 5),
        "encoder_bitwise_unchanged": enc_unchanged,
        "sha256": sha256_file(last_ckpt),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "smoke": args.smoke,
    }
    (out_dir / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"DONE V3-Stage2-M5 -> {last_ckpt} (enc_unchanged={enc_unchanged}, {meta['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
