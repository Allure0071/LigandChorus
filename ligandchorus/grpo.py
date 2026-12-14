"""Group Relative Policy Optimization (GRPO) for LigandChorus parallel decoders.

Compatible with both V1 (LigandChorus frozen-encoder 3-layer decoder) and duck-typed
V2 (LigandChorusV2 virtual-Cbeta 4-layer edge-updated decoder).

Key mathematical properties:
- Exact Schulman k3 KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0
  (strictly non-negative, zero iff pi == ref; avoids CatIF-RL's clipped MSE proxy).
- Group-relative advantage with zero-variance guard.
- Optional higher KL protection on M-CSA catalytic positions and optional SFT anchor loss.
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .sampling import sample as sample_v1


@dataclass
class GRPOConfig:
    group_size: int = 8
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    catalytic_kl_mult: float = 2.0
    sft_anchor_weight: float = 0.1
    sft_label_smoothing: float = 0.05
    sample_inside_temp: float = 0.22
    sample_outside_temp: float = 0.28
    sample_steps: int = 20
    v2_rounds: int = 3
    v2_refine_rounds: int = 1
    v2_remask_frac: float = 0.20
    v2_shell_bonus: float = -0.15
    eval_mask_fraction: float = 0.5
    token_adv_weight: float = 0.7
    max_grad_norm: float = 1.0
    lock_catalytic_positions: bool = False


def prepare_policy_for_grpo(policy_model):
    """Put policy into deterministic RL mode (frozen encoder, dropout disabled, decoder grads enabled).

    Standard PPO/GRPO/DPO practice: V2 DecLayers use dropout=0.1, which otherwise introduces
    stochastic mismatch between policy, old_policy, and ref_model log-probabilities.
    Setting eval() disables Dropout while preserving requires_grad and LayerNorm behavior.
    """
    policy_model.eval()
    if hasattr(policy_model, "ligandmpnn"):
        for p in policy_model.ligandmpnn.parameters():
            p.requires_grad_(False)
    return policy_model


def compute_group_advantages(rewards: Sequence[float] | np.ndarray | torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute zero-mean unit-variance group-relative advantages with zero-variance guard."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim != 1 or r.numel() == 0:
        raise ValueError("rewards must be a non-empty 1D sequence")
    std = r.std(unbiased=False)
    if float(std.item()) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + eps)


def k3_kl_divergence(log_pi: torch.Tensor, log_ref: torch.Tensor) -> torch.Tensor:
    """Return a non-negative Schulman k3 point estimate for each sampled token.

    With inactive clipping, its expectation equals D_KL(policy || reference)
    when tokens are drawn from the policy at the same state and temperature as
    the evaluated probabilities. Here the probabilities describe a single
    masked conditional prediction.
    """
    log_ratio = (log_ref - log_pi).clamp(-20.0, 20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def _encode_structure(model, feature_dict: Mapping[str, torch.Tensor]):
    """Uniform encode wrapper supporting both V2 (model.encode) and V1 (frozen ligandmpnn.encode)."""
    if hasattr(model, "encode"):
        return model.encode(feature_dict)
    with torch.no_grad():
        return model.ligandmpnn.encode(feature_dict)


def _decode_logits(model, encoded, mask: torch.Tensor, noisy: torch.Tensor, clock: torch.Tensor) -> torch.Tensor:
    """Uniform decode wrapper supporting both V1 and V2 models."""
    return model.decode(encoded, mask, noisy, clock)[:, :, :20]


def candidate_token_logprobs(
    model,
    feature_dict: Mapping[str, torch.Tensor],
    candidates: torch.Tensor,
    eval_mask: torch.Tensor,
    context_keep_mask: torch.Tensor,
    *,
    encoded=None,
) -> torch.Tensor:
    """Compute per-token log P_model(candidate_i | context_keep) on eval_mask positions.

    Args:
        model: LigandChorus V1 or V2 module.
        feature_dict: Single-structure feature dict ([1, L, ...]).
        candidates: [G, L] integer token sequences in 0..19.
        eval_mask: [G, L] bool mask of positions whose log-probs are evaluated.
        context_keep_mask: [G, L] bool mask of unmasked context positions visible to decoder.
        encoded: Optional cached encoder output for the single structure.

    Returns:
        [G, L] float32 log-probabilities (0.0 outside eval_mask).
    """
    device = candidates.device
    g, length = candidates.shape
    if encoded is None:
        encoded = _encode_structure(model, feature_dict)

    mask = feature_dict["mask"].to(device).expand(g, -1)
    if isinstance(encoded, tuple) and len(encoded) == 5:
        h_V, h_E, E_idx, vcb_emb, shell = encoded
        enc_g = (
            h_V.expand(g, *h_V.shape[1:]),
            h_E.expand(g, *h_E.shape[1:]),
            E_idx.expand(g, *E_idx.shape[1:]),
            vcb_emb.expand(g, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
            shell.expand(g, *shell.shape[1:]),
        )
    else:
        h_V, h_E, E_idx = encoded
        enc_g = (
            h_V.expand(g, *h_V.shape[1:]),
            h_E.expand(g, *h_E.shape[1:]),
            E_idx.expand(g, *E_idx.shape[1:]),
        )

    noisy = candidates.clone()
    noisy[~context_keep_mask] = 20
    valid_total = (eval_mask | context_keep_mask).sum(dim=-1).clamp_min(1).float()
    clock = context_keep_mask.sum(dim=-1).float() / valid_total

    logits = _decode_logits(model, enc_g, mask, noisy, clock).float()  # [G, L, 20]
    log_probs = F.log_softmax(logits, dim=-1)
    safe_tok = candidates.clamp(0, 19)
    tok_lp = log_probs.gather(-1, safe_tok.unsqueeze(-1)).squeeze(-1)
    return torch.where(eval_mask, tok_lp, torch.zeros_like(tok_lp))


@torch.inference_mode()
def draw_group_candidates(
    policy_model,
    feature_dict: Mapping[str, torch.Tensor],
    native: torch.Tensor,
    target_mask: torch.Tensor,
    cfg: GRPOConfig,
    *,
    seed: int,
    catalytic_positions: Sequence[int] | None = None,
) -> torch.Tensor:
    """Sample G candidate sequences for one enzyme backbone (supporting V1 and V2 models)."""
    was_training = policy_model.training
    policy_model.eval()
    try:
        device = feature_dict["X"].device
        if hasattr(policy_model, "sample_v2"):
            enc = policy_model.encode(feature_dict)
            mask = feature_dict["mask"].to(device)
            design = mask.bool() & target_mask.unsqueeze(0).bool().to(device)
            candidates = policy_model.sample_v2(
                enc,
                mask,
                design,
                samples=cfg.group_size,
                inside=cfg.sample_inside_temp,
                outside=cfg.sample_outside_temp,
                rounds=cfg.v2_rounds,
                refine_rounds=cfg.v2_refine_rounds,
                remask_frac=cfg.v2_remask_frac,
                shell_bonus=cfg.v2_shell_bonus,
                seed=seed,
            )
        else:
            candidates = sample_v1(
                policy_model,
                feature_dict,
                samples=cfg.group_size,
                steps=cfg.sample_steps,
                seed=seed,
                inside=cfg.sample_inside_temp,
                outside=cfg.sample_outside_temp,
            )
        # Preserve native tokens outside supervised target chain (and optionally lock catalytic motif)
        non_target = ~target_mask.bool().to(device)
        if non_target.any():
            candidates[:, non_target] = native.to(device)[non_target].unsqueeze(0)
        if cfg.lock_catalytic_positions and catalytic_positions:
            c_idx = torch.as_tensor(catalytic_positions, dtype=torch.long, device=device)
            candidates[:, c_idx] = native.to(device)[c_idx].unsqueeze(0)
        return candidates
    finally:
        if was_training:
            policy_model.train()
            if not getattr(policy_model, "unfreeze_encoder", False) and hasattr(policy_model, "ligandmpnn"):
                policy_model.ligandmpnn.eval()


def build_grpo_eval_masks(
    target_mask: torch.Tensor,
    group_size: int,
    mask_fraction: float,
    generator: torch.Generator,
    *,
    pinned_positions: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample shared-structure masked evaluation positions for parallel-decoder log-prob.

    When `pinned_positions` is supplied, those residues are forced into `context_keep`
    and excluded from `eval_mask` so policy log-probs are evaluated conditioned on the
    unmasked catalytic core.
    """
    device = target_mask.device
    L = int(target_mask.shape[0])
    valid_1d = target_mask.bool()
    pin_1d = torch.zeros_like(valid_1d)
    if pinned_positions:
        p_idx = [int(p) for p in pinned_positions if 0 <= int(p) < L]
        if p_idx:
            pin_1d[p_idx] = True
            pin_1d = pin_1d & valid_1d

    eval_eligible_1d = valid_1d & (~pin_1d)
    if not bool(eval_eligible_1d.any()):
        eval_eligible_1d = valid_1d
        pin_1d = torch.zeros_like(valid_1d)

    valid = valid_1d.unsqueeze(0).expand(group_size, -1)
    eligible = eval_eligible_1d.unsqueeze(0).expand(group_size, -1)
    u = torch.rand((group_size, L), device=device, generator=generator)
    eval_mask = eligible & (u < mask_fraction)
    # Guarantee at least one evaluated position per candidate
    empty_rows = ~eval_mask.any(dim=-1)
    if empty_rows.any():
        first_valid = torch.nonzero(eval_eligible_1d, as_tuple=False)[0, 0]
        eval_mask[empty_rows, first_valid] = True
    context_keep = valid & ~eval_mask
    return eval_mask, context_keep


def grpo_loss_for_group(
    policy_model,
    ref_model,
    feature_dict: Mapping[str, torch.Tensor],
    native: torch.Tensor,
    target_mask: torch.Tensor,
    candidates: torch.Tensor,
    rewards: Sequence[float] | np.ndarray | torch.Tensor,
    cfg: GRPOConfig,
    *,
    generator: torch.Generator,
    old_logprobs: torch.Tensor | None = None,
    eval_mask: torch.Tensor | None = None,
    context_keep: torch.Tensor | None = None,
    catalytic_positions: Sequence[int] | None = None,
    pinned_positions: Sequence[int] | None = None,
    token_advantages: np.ndarray | torch.Tensor | None = None,
    sft_replay_batch: tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor] | None = None,
    sft_replay_ratio: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO surrogate loss with a k3 KL estimate and optional SFT anchor.

    When ``token_advantages`` ([G, L] zero-mean per-residue advantages) is supplied and
    ``cfg.token_adv_weight > 0``, blends sequence-level and residue-level advantages at
    token resolution to eliminate O(sqrt(L)) credit-assignment noise on long enzymes.
    """
    device = candidates.device
    g, length = candidates.shape
    advantages = compute_group_advantages(rewards).to(device)

    if eval_mask is None or context_keep is None:
        eval_mask, context_keep = build_grpo_eval_masks(
            target_mask, g, cfg.eval_mask_fraction, generator, pinned_positions=pinned_positions
        )

    pol_enc = _encode_structure(policy_model, feature_dict)
    pol_lp = candidate_token_logprobs(
        policy_model, feature_dict, candidates, eval_mask, context_keep, encoded=pol_enc
    )

    with torch.no_grad():
        ref_lp = candidate_token_logprobs(
            ref_model, feature_dict, candidates, eval_mask, context_keep
        )
        base_lp = old_logprobs.to(device) if old_logprobs is not None else pol_lp.detach()

    if token_advantages is not None and cfg.token_adv_weight > 0.0:
        tok_adv = torch.as_tensor(token_advantages, dtype=torch.float32, device=device)
        if tok_adv.shape != (g, length):
            raise ValueError(f"Expected token_advantages shape {(g, length)}, got {tuple(tok_adv.shape)}")
        alpha = float(cfg.token_adv_weight)
        eff_adv = (1.0 - alpha) * advantages.unsqueeze(-1) + alpha * tok_adv
        tok_ratio = torch.exp((pol_lp - base_lp).clamp(-10.0, 10.0))
        unclipped = tok_ratio * eff_adv
        clipped = tok_ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * eff_adv
        mask_f = eval_mask.float()
        pg_loss = -(torch.minimum(unclipped, clipped) * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        ratio_mean = float((tok_ratio * mask_f).sum().item() / mask_f.sum().clamp_min(1.0).item())
        adv_abs_mean = float((eff_adv.abs() * mask_f).sum().item() / mask_f.sum().clamp_min(1.0).item())
    else:
        # Pure sequence-level mean log-prob ratio over evaluated tokens
        tok_counts = eval_mask.sum(dim=-1).clamp_min(1).float()
        seq_log_ratio = ((pol_lp - base_lp) * eval_mask.float()).sum(dim=-1) / tok_counts
        ratio = torch.exp(seq_log_ratio.clamp(-10.0, 10.0))
        unclipped = ratio * advantages
        clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
        pg_loss = -torch.minimum(unclipped, clipped).mean()
        ratio_mean = float(ratio.mean().item())
        adv_abs_mean = float(advantages.abs().mean().item())

    # Token-level k3 KL estimate with optional higher weight on catalytic residues.
    kl_tok = k3_kl_divergence(pol_lp, ref_lp)
    kl_w = eval_mask.float()
    if catalytic_positions and cfg.catalytic_kl_mult != 1.0:
        c_idx = torch.as_tensor(catalytic_positions, dtype=torch.long, device=device)
        kl_w = kl_w.clone()
        kl_w[:, c_idx] = kl_w[:, c_idx] * float(cfg.catalytic_kl_mult)
    kl_mean = (kl_tok * kl_w).sum() / kl_w.sum().clamp_min(1.0)

    total_loss = pg_loss + cfg.kl_beta * kl_mean

    # Optional supervised anchor on native sequence (+ Scheme-2 general-pool SFT replay)
    sft_val = 0.0
    sft_gen_val = None
    if cfg.sft_anchor_weight > 0.0:
        def _sft_ce(f_dict, nat, t_mask, enc=None):
            if hasattr(policy_model, "compute_loss"):
                return policy_model.compute_loss(
                    f_dict,
                    nat.unsqueeze(0).to(device),
                    loss_mask=t_mask.unsqueeze(0).bool().to(device),
                    generator=generator,
                )
            valid_1 = t_mask.bool().to(device)
            t_keep = 0.15 + 0.70 * torch.rand((1,), device=device, generator=generator)
            u_sft = torch.rand((1, nat.shape[0]), device=device, generator=generator)
            keep_sft = valid_1.unsqueeze(0) & (u_sft < t_keep.unsqueeze(-1))
            pred_sft = valid_1.unsqueeze(0) & ~keep_sft
            if not pred_sft.any():
                first_v = torch.nonzero(valid_1, as_tuple=False)[0, 0]
                pred_sft[0, first_v] = True
                keep_sft[0, first_v] = False
            noisy_nat = nat.unsqueeze(0).to(device).clone()
            noisy_nat[~keep_sft] = 20
            clock_sft = keep_sft.sum(dim=-1).float() / valid_1.sum().clamp_min(1).float()
            enc_use = enc if enc is not None else _encode_structure(policy_model, f_dict)
            logits_sft = _decode_logits(policy_model, enc_use, f_dict["mask"].to(device), noisy_nat, clock_sft).float()
            targets_sft = nat.unsqueeze(0).to(device).clamp(0, 19)
            return F.cross_entropy(
                logits_sft[pred_sft],
                targets_sft[pred_sft],
                label_smoothing=float(cfg.sft_label_smoothing),
            )

        enz_sft = _sft_ce(feature_dict, native, target_mask, enc=pol_enc)
        if sft_replay_batch is not None and sft_replay_ratio > 0.0:
            gen_feat, gen_nat, gen_mask = sft_replay_batch
            gen_sft = _sft_ce(gen_feat, gen_nat, gen_mask)
            r = min(max(float(sft_replay_ratio), 0.0), 1.0)
            sft_loss = (1.0 - r) * enz_sft + r * gen_sft
            sft_gen_val = float(gen_sft.item())
        else:
            sft_loss = enz_sft
        total_loss = total_loss + cfg.sft_anchor_weight * sft_loss
        sft_val = float(sft_loss.item())

    stats = {
        "total_loss": float(total_loss.item()),
        "pg_loss": float(pg_loss.item()),
        "kl_k3": float(kl_mean.item()),
        "sft_anchor": sft_val,
        "reward_mean": float(torch.as_tensor(rewards, dtype=torch.float32).mean().item()),
        "reward_std": float(torch.as_tensor(rewards, dtype=torch.float32).std(unbiased=False).item()),
        "adv_abs_mean": adv_abs_mean,
        "ratio_mean": ratio_mean,
    }
    if sft_gen_val is not None:
        stats["sft_general_replay"] = sft_gen_val
    return total_loss, stats
