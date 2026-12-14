"""Stage-3 M5 Pareto-Gated Spatial-Decoupled QM-DPO & Stability Hinge Primitives.

Cleanly encapsulates the exact post-training mechanics verified on V2.3-M5 and V3-Stage2-M5:
  - Pareto conflict gate removing QM pairs that degrade pocket stability or conservation.
  - Pocket-masked margin-weighted QM-DPO loss with forward KL regularization (V2 & V3 compatible).
  - Mutated-site `sum(-ddG)` group-median-centered ThermoMPNN-2025 stability hinge gate.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class QMDPOConfig:
    beta: float = 2.0
    kl_weight: float = 0.20
    pocket_only: bool = True
    max_context_keep: float = 0.85
    margin_norm: float = 20.0
    min_margin_weight: float = 0.5
    max_margin_weight: float = 2.0


def pareto_accepts_pair(
    dg_gain: float,
    pocket_dth_sum: float,
    pocket_dvg: float,
    *,
    min_dg_gain: float = 2.0,
    min_dth_sum: float = -1.5,
    min_dvg: float = -0.25,
) -> bool:
    """Return True iff a QM preference pair clears binding gain without evolutionary/stability collapse."""
    return (dg_gain >= min_dg_gain) and (pocket_dth_sum >= min_dth_sum) and (pocket_dvg >= min_dvg)


def compute_thermompnn_hinge_gates(
    cand_tokens_np: np.ndarray,
    wt_tokens_np: np.ndarray,
    thermompnn_table: np.ndarray,
    *,
    floor: float = -2.0,
    scale: float = 3.0,
    min_gate: float = 0.25,
) -> np.ndarray:
    """Compute per-candidate hinge gates from mutated-site `sum(-ddG)` centered at group median."""
    group_size = cand_tokens_np.shape[0]
    th_sum = np.empty(group_size, dtype=np.float64)
    for g in range(group_size):
        mut = cand_tokens_np[g] != wt_tokens_np
        th_sum[g] = float(thermompnn_table[mut, cand_tokens_np[g][mut]].sum()) if mut.any() else 0.0
    th_rel = th_sum - float(np.median(th_sum))
    deficit = np.maximum(0.0, floor - th_rel)
    return np.maximum(min_gate, np.exp(-deficit / scale))


def _encode_from_static(model, static_enc, X: torch.Tensor | None, ctx48):
    if hasattr(model, "encode_from_static"):
        return model.encode_from_static(static_enc, X, ctx48)
    return model.apply_vcb(static_enc)


def compute_pocket_qm_dpo_loss(
    policy,
    ref_policy,
    static_enc,
    mask: torch.Tensor,
    valid: torch.Tensor,
    y_winner: torch.Tensor,
    y_loser: torch.Tensor,
    shell_positions: Sequence[int],
    dg_gain: float,
    cfg: QMDPOConfig,
    generator: torch.Generator,
    *,
    X: torch.Tensor | None = None,
    ctx48=None,
    pinned_positions: Sequence[int] | None = None,
) -> torch.Tensor | None:
    """Compute margin-weighted pocket-masked QM-DPO + forward KL loss for V2 or V3 policies.

    When `pinned_positions` is provided, those catalytic anchor residues are always kept
    unmasked as conditioning context and excluded from both `diff_mask` and masked KL.
    """
    device = valid.device
    L = int(valid.shape[-1])
    pin_mask = torch.zeros_like(valid)
    if pinned_positions:
        p_idx = [int(p) for p in pinned_positions if 0 <= int(p) < L]
        if p_idx:
            pin_mask[0, p_idx] = True
            pin_mask = pin_mask & valid

    diff_mask = valid & (~pin_mask) & (y_winner != y_loser)
    if cfg.pocket_only:
        pkt_mask = torch.zeros_like(valid)
        idx = [int(p) for p in shell_positions if 0 <= int(p) < L]
        if idx:
            pkt_mask[0, idx] = True
        pkt_diff = diff_mask & pkt_mask
        if bool(pkt_diff.any()):
            diff_mask = pkt_diff
    if not bool(diff_mask.any()):
        return None

    t_frac = cfg.max_context_keep * float(torch.rand((), device=device, generator=generator).item())
    u = torch.rand(valid.shape, device=device, generator=generator)
    keep = (valid & (~diff_mask) & (u < t_frac)) | pin_mask
    masked = valid & (~keep)
    noisy = y_winner.masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        ref_enc = _encode_from_static(ref_policy, static_enc, X, ctx48)
        ref_logits = ref_policy.decode(ref_enc, mask, noisy, clock)[:, :, :20].float()
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_prob = ref_logp.exp()

    pol_enc = _encode_from_static(policy, static_enc, X, ctx48)
    pol_logits = policy.decode(pol_enc, mask, noisy, clock)[:, :, :20].float()
    pol_logp = F.log_softmax(pol_logits, dim=-1)

    pol_w = pol_logp.gather(-1, y_winner.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    pol_l = pol_logp.gather(-1, y_loser.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_w = ref_logp.gather(-1, y_winner.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]
    ref_l = ref_logp.gather(-1, y_loser.clamp_max(19).unsqueeze(-1)).squeeze(-1)[diff_mask]

    delta = ((pol_w - ref_w) - (pol_l - ref_l)).mean()
    w_margin = min(max(float(dg_gain) / cfg.margin_norm, cfg.min_margin_weight), cfg.max_margin_weight)
    loss_dpo = w_margin * (-F.logsigmoid(cfg.beta * delta))
    loss_kl = (ref_prob[masked] * (ref_logp[masked] - pol_logp[masked])).sum(dim=-1).mean()
    return loss_dpo + cfg.kl_weight * loss_kl
