#!/usr/bin/env python3
"""Path-agnostic Stage-3 M5 (Pareto-Gated Spatial-Decoupled Co-Train) training runner.

Combines:
  - Branch A (Full-Chain Scaffold): Group-Relative Policy Optimization (GRPO) with
    evolutionary consensus rewards x ThermoMPNN-2025 sum(-ddG) stability hinge +
    Clean Plan A memmap SFT replay + Schulman k3 KL anchor.
  - Branch B (Active Pocket): Interleaved Pareto-gated pocket-masked QM-DPO loss.
  - Differential learning rates (`lr_adapter` vs `lr_decoder`) and bitwise frozen
    official LigandMPNN encoder verification.
"""

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ligandchorus.data import MmapPool, load_record, structure_to_feature_dict
from ligandchorus.models import load_checkpoint, sha256_file, verify_encoder_frozen
from ligandchorus.post_training import (
    AA_TO_IDX,
    GRPOConfig,
    QMDPOConfig,
    compute_pocket_qm_dpo_loss,
    compute_spatial_token_advantages,
    compute_spatial_zones,
    compute_thermompnn_hinge_gates,
    grpo_loss_for_group,
    pareto_accepts_pair,
    prepare_policy_for_grpo,
    rank_percentiles,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v3_m5_onpolicy.json"


def _load_online_scorer(scorer_script: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("_online_modeb_scorer", scorer_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load OnlineModeBScorer module from {scorer_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OnlineModeBScorer(device)


def _build_qm_enc_cache(policy, pairs: list[dict], device: torch.device) -> dict:
    cache = {}
    unique_paths = {row["key"]: Path(row["npz_path"]) for row in pairs}
    with torch.no_grad():
        for key, npz_path in unique_paths.items():
            rec = load_record(npz_path)
            feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25, include_ctx48=True)
            static_enc = policy.encode_static(feat)
            cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "X": feat["X"].detach().cpu(),
                "ctx48": tuple(t.detach().cpu() for t in feat["_ctx48"]),
                "mask": feat["mask"].detach().cpu(),
                "valid": (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu(),
            }
    return cache


def _general_sft_step(
    policy,
    general_pool: MmapPool,
    device: torch.device,
    rng: random.Random,
    gen: torch.Generator,
    *,
    label_smoothing: float = 0.05,
) -> torch.Tensor | None:
    idx = rng.randrange(len(general_pool))
    feat, lm, _ = general_pool.fetch_on_device(idx, device, include_ctx48=True)
    valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
    if not bool(valid.any()):
        return None
    with torch.no_grad():
        static_enc = policy.encode_static(feat)
    t_frac = 0.85 * float(torch.rand((), device=device, generator=gen).item())
    keep = valid & (torch.rand(valid.shape, device=device, generator=gen) < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None
    noisy = feat["S"].masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
    enc = policy.encode_from_static(static_enc, feat["X"], feat["_ctx48"])
    logits = policy.decode(enc, feat["mask"], noisy, clock)[:, :, :20].float()
    return F.cross_entropy(logits[masked], feat["S"][masked], label_smoothing=label_smoothing)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="M5 JSON hyperparameter config")
    ap.add_argument("--stage2-ckpt", type=Path, required=True, help="V3 Stage-2 checkpoint (.pt)")
    ap.add_argument("--pairs-file", type=Path, required=True, help="Pareto-gated QM preference pairs JSONL")
    ap.add_argument("--evo-pool", type=Path, required=True, help="Evolutionary RL enzyme pool JSONL")
    ap.add_argument("--evo-cache-dir", type=Path, required=True, help="Directory of per-enzyme .npz reward caches")
    ap.add_argument("--general-mmap", type=Path, required=True, help="Clean Plan A MmapPool directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and protocol.json")
    ap.add_argument(
        "--online-scorer-script",
        type=Path,
        default=None,
        help="Optional Python file defining OnlineModeBScorer (ProSST-2048 + ESM3-1.4B). If omitted, scores VespaG + ThermoMPNN cache.",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-release-date", default="2025-07-31")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="Short 8-step gradient & freeze verification run")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg_raw = json.loads(args.config.read_text(encoding="utf-8"))
    opt_cfg = cfg_raw["optimization"]
    grpo_raw = cfg_raw["grpo"]
    evo_cfg = cfg_raw["evo_rewards"]
    qm_raw = cfg_raw["qm_dpo"]

    total_steps = 8 if args.smoke else (args.total_steps or int(opt_cfg["total_steps"]))
    grad_accum = 4 if args.smoke else (args.grad_accum or int(opt_cfg["grad_accum"]))
    seed = int(opt_cfg["seed"]) if args.seed is None else args.seed
    device = torch.device(args.device)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    raw_pairs = [json.loads(ln) for ln in args.pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = [
        row for row in raw_pairs
        if pareto_accepts_pair(
            float(row["dG_gain"]),
            float(row.get("pocket_dth_sum", 0.0)),
            float(row.get("pocket_dvg", 0.0)),
            min_dg_gain=float(qm_raw["pareto_min_dg_gain"]),
            min_dth_sum=float(qm_raw["pareto_min_dth_sum"]),
            min_dvg=float(qm_raw["pareto_min_dvg"]),
        )
    ]
    if args.smoke:
        pairs = pairs[:12]
    if not pairs:
        raise ValueError("No QM preference pairs passed Pareto gating")

    pool_rows = [json.loads(ln) for ln in args.evo_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
    required_keys = {"vespag_v2", "thermompnn25"}
    if args.online_scorer_script is not None:
        required_keys |= {"prosst_ss", "esm3_st"}
    ready_evo = []
    for row in pool_rows:
        cp = args.evo_cache_dir / f"{row['key']}.npz"
        if cp.is_file():
            with np.load(cp) as z:
                if required_keys.issubset(set(z.files)):
                    ready_evo.append(row)
        if args.smoke and len(ready_evo) >= 12:
            break
    if not ready_evo:
        raise ValueError(f"No ready evolutionary cache records found in {args.evo_cache_dir}")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    policy, kind = load_checkpoint(args.stage2_ckpt, device)
    if kind != "v3_stage2":
        raise ValueError(f"Expected a v3_stage2 checkpoint, got '{kind}'")
    enc_snap = {k: v.detach().cpu().clone() for k, v in policy.ligandmpnn.state_dict().items()}
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    online_scorer = _load_online_scorer(args.online_scorer_script, device) if args.online_scorer_script else None
    general_pool = MmapPool(args.general_mmap, max_release_date=args.max_release_date)
    qm_cache = _build_qm_enc_cache(policy, pairs, device)

    ad_params = [p for p in policy.adapter_parameters() if p.requires_grad]
    dec_params = list(policy.decoder_parameters())
    trainable = ad_params + dec_params
    optimizer = torch.optim.AdamW(
        [
            {"params": ad_params, "lr": float(opt_cfg["lr_adapter"]), "weight_decay": float(opt_cfg["weight_decay"])},
            {"params": dec_params, "lr": float(opt_cfg["lr_decoder"]), "weight_decay": float(opt_cfg["weight_decay"])},
        ]
    )
    planned_updates = max(1, total_steps // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=1e-7)

    spatial_decouple = bool(grpo_raw.get("spatial_decouple", False))
    grpo_cfg = GRPOConfig(
        group_size=int(grpo_raw["group_size"]),
        clip_eps=float(grpo_raw["clip_eps"]),
        kl_beta=float(grpo_raw["kl_beta"]),
        catalytic_kl_mult=float(grpo_raw.get("catalytic_kl_mult", 2.0)),
        token_adv_weight=float(grpo_raw.get("token_adv_weight", 0.0)),
        sft_anchor_weight=0.0,
        v2_rounds=int(grpo_raw["v2_rounds"]),
        v2_refine_rounds=int(grpo_raw["v2_refine_rounds"]),
        v2_remask_frac=float(grpo_raw["v2_remask_frac"]),
        v2_shell_bonus=float(grpo_raw["v2_shell_bonus"]),
        eval_mask_fraction=float(grpo_raw["eval_mask_fraction"]),
    )
    qm_cfg = QMDPOConfig(
        beta=float(qm_raw["beta"]),
        kl_weight=float(qm_raw["kl_weight"]),
        pocket_only=bool(qm_raw["pocket_only"]),
        max_context_keep=float(qm_raw["max_context_keep"]),
        margin_norm=float(qm_raw["margin_norm"]),
        min_margin_weight=float(qm_raw["min_margin_weight"]),
        max_margin_weight=float(qm_raw["max_margin_weight"]),
    )

    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "dpo": [], "sft": [], "gate_act": []}
    init_ad_gate = float(policy.adapter.gate.detach().abs().mean().item())
    interleave_every = int(qm_raw["interleave_every"])
    lambda_qm = float(qm_raw["lambda_qm"])
    sft_weight = float(grpo_raw["sft_replay_weight"])
    sft_ls = float(grpo_raw["sft_label_smoothing"])

    for step in range(1, total_steps + 1):
        row_evo = ready_evo[rng.randrange(len(ready_evo))]
        rec = load_record(Path(row_evo["npz_path"]))
        feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25, include_ctx48=True)
        mask = feat["mask"]
        valid = mask.bool() & feat["chain_mask"].bool()
        wt_S = feat["S"][0]
        L = int(wt_S.shape[0])

        with np.load(args.evo_cache_dir / f"{row_evo['key']}.npz") as z:
            vg_tab = z["vespag_v2"].astype(np.float32)
            th_tab = z["thermompnn25"].astype(np.float32)
            prosst_ss = z["prosst_ss"] if "prosst_ss" in z.files else None
            esm3_st = z["esm3_st"] if "esm3_st" in z.files else None

        policy.eval()
        with torch.no_grad():
            enc_pol = policy.encode(feat)
            cands = policy.sample_v2(
                enc_pol,
                mask,
                valid,
                samples=grpo_cfg.group_size,
                inside=float(grpo_raw["rollout_inside_temp"]),
                outside=float(grpo_raw["rollout_outside_temp"]),
                rounds=grpo_cfg.v2_rounds,
                refine_rounds=grpo_cfg.v2_refine_rounds,
                remask_frac=grpo_cfg.v2_remask_frac,
                shell_bonus=grpo_cfg.v2_shell_bonus,
                seed=seed + step,
            )

        cands_np = cands.clamp(0, 19).cpu().numpy()
        wt_np = wt_S.clamp(0, 19).cpu().numpy()
        pos_arange = np.arange(L)
        vg_scores = np.array([float(vg_tab[pos_arange, cands_np[g]].mean()) for g in range(grpo_cfg.group_size)])

        core_positions = None
        zero_pg_pos = None
        tok_adv = None
        hinge_mask = None
        if spatial_decouple:
            core_mask, pocket_mask, scaffold_mask = compute_spatial_zones(
                feat["X"][0].detach().cpu().numpy(),
                feat["Y"][0].detach().cpu().numpy(),
                feat["Y_m"][0].detach().cpu().numpy(),
                valid_mask=valid[0].detach().cpu().numpy(),
                core_cutoff=float(grpo_raw.get("core_cutoff", 5.0)),
                pocket_cutoff=float(grpo_raw.get("pocket_cutoff", 8.0)),
            )
            core_positions = np.flatnonzero(core_mask).tolist()
            if bool(grpo_raw.get("zero_pg_on_core", True)):
                zero_pg_pos = core_positions
            if bool(grpo_raw.get("scaffold_only_hinge", True)) and scaffold_mask.any():
                hinge_mask = scaffold_mask
            if grpo_cfg.token_adv_weight > 0.0:
                tok_adv = compute_spatial_token_advantages(
                    cands_np,
                    th_tab,
                    vg_tab,
                    core_mask,
                    pocket_mask,
                    w_scaffold_thermo=float(grpo_raw.get("w_scaffold_thermo", 0.65)),
                    w_scaffold_vespag=float(grpo_raw.get("w_scaffold_vespag", 0.35)),
                    w_pocket_vespag=float(grpo_raw.get("w_pocket_vespag", 0.50)),
                    w_core_vespag=float(grpo_raw.get("w_core_vespag", 0.0)),
                    thermo_scale_floor=float(grpo_raw.get("thermo_scale_floor", 0.35)),
                    vespag_scale_floor=float(grpo_raw.get("vespag_scale_floor", 0.50)),
                    clip_val=float(grpo_raw.get("tok_adv_clip", 2.0)),
                )

        gates = compute_thermompnn_hinge_gates(
            cands_np,
            wt_np,
            th_tab,
            floor=float(evo_cfg["thermompnn_hinge_floor"]),
            scale=float(evo_cfg["thermompnn_hinge_scale"]),
            min_gate=float(evo_cfg["thermompnn_hinge_min_gate"]),
            active_mask=hinge_mask,
        )

        if online_scorer is not None:
            ca = feat["X"][0, :, 1, :].detach().cpu().numpy()
            Y_loc = feat["Y"][0].detach().cpu().numpy()
            Ym_loc = feat["Y_m"][0].detach().cpu().numpy()
            d_lig = (np.linalg.norm(ca[:, None, :] - Y_loc, axis=-1) + (1.0 - Ym_loc) * 1e6).min(axis=-1)
            pkt_bool = (d_lig <= 7.5) & (mask[0].cpu().numpy() > 0.5)
            if pkt_bool.sum() < 4:
                pkt_bool = np.ones(L, dtype=bool)
            pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)
            r_fit = (
                float(evo_cfg["w_vespag"]) * rank_percentiles(vg_scores)
                + float(evo_cfg["w_prosst"]) * rank_percentiles(pr_scores)
                + float(evo_cfg["w_esm3"]) * rank_percentiles(e3_scores)
            )
        else:
            r_fit = rank_percentiles(vg_scores)
        rewards = (r_fit * gates).astype(np.float32)

        loss_rl, grpo_stats = grpo_loss_for_group(
            policy,
            ref_policy,
            feat,
            wt_S,
            valid[0],
            cands,
            rewards,
            grpo_cfg,
            generator=gen,
            catalytic_positions=core_positions,
            zero_pg_positions=zero_pg_pos,
            token_advantages=tok_adv,
        )
        loss_sft = _general_sft_step(policy, general_pool, device, rng, gen, label_smoothing=sft_ls)
        loss_evo = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)
        (loss_evo / grad_accum).backward()

        recent["kl"].append(float(grpo_stats["kl_k3"]))
        recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
        recent["gate_act"].append(float((gates < 0.999).mean()))

        if step % interleave_every == 0:
            row_qm = pairs[rng.randrange(len(pairs))]
            ce = qm_cache[row_qm["key"]]
            y_w = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row_qm["winner_seq"]]], dtype=torch.long, device=device)
            y_l = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row_qm["loser_seq"]]], dtype=torch.long, device=device)
            loss_qm = compute_pocket_qm_dpo_loss(
                policy,
                ref_policy,
                tuple(t.to(device) for t in ce["static_enc"]),
                ce["mask"].to(device),
                ce["valid"].to(device),
                y_w,
                y_l,
                row_qm["shell_positions"],
                float(row_qm["dG_gain"]),
                qm_cfg,
                gen,
                X=ce["X"].to(device),
                ctx48=tuple(t.to(device) for t in ce["ctx48"]),
            )
            if loss_qm is not None:
                recent["dpo"].append(float(loss_qm.item()))
                ((lambda_qm * loss_qm) / max(1, grad_accum // interleave_every)).backward()

        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(opt_cfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 100 == 0 or step == total_steps:
            dpo_m = float(np.mean(recent["dpo"][-25:])) if recent["dpo"] else 0.0
            ad_g = float(policy.adapter.gate.detach().abs().mean().item())
            print(
                f"[V3-M5 {step:4d}/{total_steps} upd={updates:3d}] "
                f"kl={np.mean(recent['kl'][-50:]):.5f} dpo={dpo_m:.4f} "
                f"sft={np.mean(recent['sft'][-50:]):.3f} gate_act={np.mean(recent['gate_act'][-50:])*100:.1f}% "
                f"ad_gate={ad_g:.4f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    if not verify_encoder_frozen(policy, enc_snap):
        raise RuntimeError("FATAL: Official LigandMPNN encoder parameters diverged during post-training")

    ckpt_out = policy.save_checkpoint(out_dir / "v3_stage2_m5_last.pt")
    protocol = {
        "method": cfg_raw["stage"],
        "config_path": str(args.config),
        "init_stage2_ckpt": str(args.stage2_ckpt),
        "init_stage2_sha256": sha256_file(args.stage2_ckpt),
        "n_pairs": len(pairs),
        "n_evo_ready": len(ready_evo),
        "online_modeb": online_scorer is not None,
        "total_steps": total_steps,
        "grad_accum": grad_accum,
        "updates": updates,
        "init_adapter_gate_abs_mean": round(init_ad_gate, 5),
        "final_adapter_gate_abs_mean": round(float(policy.adapter.gate.detach().abs().mean().item()), 5),
        "gate_active_frac": round(float(np.mean(recent["gate_act"])), 4),
        "mean_kl_k3": round(float(np.mean(recent["kl"])), 5),
        "encoder_bitwise_unchanged": True,
        "sha256": sha256_file(ckpt_out),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "smoke": args.smoke,
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"DONE -> {ckpt_out} (sha256={protocol['sha256'][:12]}..., {protocol['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
