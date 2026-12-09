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
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-candidate hinge gates from mutated-site `sum(-ddG)` centered at group median.

    When `active_mask` (`[L]` bool) is provided (e.g., outer scaffold `> 8 A`), mutations outside
    `active_mask` are excluded so active-site functional frustration is never penalized.
    """
    group_size = cand_tokens_np.shape[0]
    th_sum = np.empty(group_size, dtype=np.float64)
    for g in range(group_size):
        mut = cand_tokens_np[g] != wt_tokens_np
        if active_mask is not None:
            mut = mut & active_mask
        th_sum[g] = float(thermompnn_table[mut, cand_tokens_np[g][mut]].sum()) if mut.any() else 0.0
    th_rel = th_sum - float(np.median(th_sum))
    deficit = np.maximum(0.0, floor - th_rel)
    return np.maximum(min_gate, np.exp(-deficit / scale))


def compute_spatial_zones(
    X_backbone: np.ndarray,
    Y: np.ndarray,
    Y_m: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    core_cutoff: float = 5.0,
    pocket_cutoff: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition enzyme residues into inner catalytic core, active pocket, and outer scaffold.

    Uses minimum of virtual-Cbeta and CA distances to valid ligand heavy atoms so side chains
    pointing directly into the active site (<= core_cutoff) are strictly protected.
    """
    X = np.asarray(X_backbone, dtype=np.float64)
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA

    L = X.shape[0]
    valid = np.ones(L, dtype=bool) if valid_mask is None else (np.asarray(valid_mask) > 0.5)
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 3:
        # Per-residue nearest ligand context [L, M, 3] with mask [L, M]
        Ym_arr = np.ones(Y_arr.shape[:2], dtype=np.float64) if Y_m is None else np.asarray(Y_m, dtype=np.float64)
        big = (1.0 - (Ym_arr > 0.5).astype(np.float64)) * 1e6
        d_cb = (np.linalg.norm(cb[:, None, :] - Y_arr, axis=-1) + big).min(axis=-1)
        d_ca = (np.linalg.norm(CA[:, None, :] - Y_arr, axis=-1) + big).min(axis=-1)
        d_min = np.minimum(d_cb, d_ca)
    else:
        if Y_m is not None:
            Y_arr = Y_arr[np.asarray(Y_m) > 0.5]
        if len(Y_arr) == 0:
            d_min = np.full(L, 99.0, dtype=np.float64)
        else:
            d_cb = np.linalg.norm(cb[:, None, :] - Y_arr[None, :, :], axis=-1).min(axis=-1)
            d_ca = np.linalg.norm(CA[:, None, :] - Y_arr[None, :, :], axis=-1).min(axis=-1)
            d_min = np.minimum(d_cb, d_ca)

    core_mask = valid & (d_min <= float(core_cutoff))
    pocket_mask = valid & (d_min <= float(pocket_cutoff))
    scaffold_mask = valid & (~pocket_mask)
    return core_mask, pocket_mask, scaffold_mask


def compute_spatial_token_advantages(
    cand_tokens_np: np.ndarray,
    thermompnn_table: np.ndarray,
    vespag_table: np.ndarray,
    core_mask: np.ndarray,
    pocket_mask: np.ndarray,
    *,
    w_scaffold_thermo: float = 0.65,
    w_scaffold_vespag: float = 0.35,
    w_pocket_vespag: float = 0.50,
    w_core_vespag: float = 0.0,
    thermo_scale_floor: float = 0.35,
    vespag_scale_floor: float = 0.50,
    clip_val: float = 2.0,
) -> np.ndarray:
    """Compute spatially-decoupled `[G, L]` per-residue GRPO advantages (`Frustra-M5`).

    - Outer scaffold (`~pocket_mask`): bounded physical-scale normalized ThermoMPNN-2025 (-ddG)
      + VespaG v2 evolutionary conservation.
    - Active pocket boundary (`pocket_mask & ~core_mask`): ZERO ThermoMPNN stability weight
      (protects local functional frustration); VespaG evolutionary conservation only.
    - Inner catalytic core (`core_mask`): ZERO ThermoMPNN stability weight; optional
      `w_core_vespag` evolutionary conservation boost (0.0 for core-frozen v1, 1.0 for v2).
    """
    G, L = cand_tokens_np.shape
    pos_idx = np.arange(L)[None, :]
    toks = np.clip(cand_tokens_np, 0, 19)
    th_vals = thermompnn_table[pos_idx, toks].astype(np.float64)  # [G, L]
    vg_vals = vespag_table[pos_idx, toks].astype(np.float64)      # [G, L]

    th_std = np.maximum(th_vals.std(axis=0, keepdims=True), float(thermo_scale_floor))
    vg_std = np.maximum(vg_vals.std(axis=0, keepdims=True), float(vespag_scale_floor))
    z_th = (th_vals - th_vals.mean(axis=0, keepdims=True)) / th_std
    z_vg = (vg_vals - vg_vals.mean(axis=0, keepdims=True)) / vg_std

    tok_adv = np.zeros((G, L), dtype=np.float32)
    scaf = ~pocket_mask
    pkt_ring = pocket_mask & (~core_mask)
    if scaf.any():
        tok_adv[:, scaf] = np.clip(
            float(w_scaffold_thermo) * z_th[:, scaf] + float(w_scaffold_vespag) * z_vg[:, scaf],
            -float(clip_val),
            float(clip_val),
        ).astype(np.float32)
    if pkt_ring.any():
        tok_adv[:, pkt_ring] = np.clip(
            float(w_pocket_vespag) * z_vg[:, pkt_ring],
            -float(clip_val),
            float(clip_val),
        ).astype(np.float32)
    if core_mask.any() and float(w_core_vespag) > 0.0:
        tok_adv[:, core_mask] = np.clip(
            float(w_core_vespag) * z_vg[:, core_mask],
            -float(clip_val),
            float(clip_val),
        ).astype(np.float32)
    return tok_adv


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
) -> torch.Tensor | None:
    """Compute margin-weighted pocket-masked QM-DPO + forward KL loss for V2 or V3 policies."""
    device = valid.device
    diff_mask = valid & (y_winner != y_loser)
    if cfg.pocket_only:
        L = int(valid.shape[-1])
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
    keep = valid & (~diff_mask) & (u < t_frac)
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
