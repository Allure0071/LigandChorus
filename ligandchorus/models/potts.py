"""Pure-PyTorch conditional GraphPotts energy head, composite NLL loss, and DLMC sampler.

Adapted from Caliby v5's factored GraphPotts formulation (Zero-sum gauge + symmetric J_ij +
Pairwise Composite Pseudo-Log-Likelihood + Discrete Langevin Monte Carlo), without external
`chroma` dependencies and with safe broadcasting/clamping for mixed-mask enzyme design.
"""

from contextlib import nullcontext
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._vendor.model_utils import gather_nodes


def symmetrize_potts_couplings(
    J: torch.Tensor,
    edge_idx: torch.Tensor,
    mask_i: torch.Tensor,
    mask_ij: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce mutual edge existence and `J_ij == J_ji^T` via vectorized reciprocal lookup."""
    batch, length, k_nbrs, states, _ = J.shape
    device = edge_idx.device
    ii = torch.arange(length, device=device)[None, :, None]
    b_idx = torch.arange(batch, device=device)[:, None, None]

    mask_f = (mask_i > 0.5)
    nbr_present = mask_f[b_idx[:, :, 0].expand(batch, length)[:, :, None], edge_idx]
    valid_e = (edge_idx != ii) & mask_f[:, :, None] & nbr_present
    if mask_ij is not None:
        valid_e = valid_e & (mask_ij > 0.5)

    # Reciprocal lookup: does edge_idx[b, j, :] contain i on a valid edge slot?
    nbr_of_nbr = edge_idx[b_idx, edge_idx]
    rec_valid_j = valid_e[b_idx, edge_idx]
    rec_match = (nbr_of_nbr == ii[:, :, :, None]) & rec_valid_j
    has_rec = valid_e & rec_match.any(-1)

    k_j = rec_match.int().argmax(-1)
    J_ji = J[b_idx, edge_idx, k_j]
    J_sym = 0.5 * (J + J_ji.transpose(-1, -2))
    mask_sym = has_rec.to(J.dtype)
    return J_sym * mask_sym[..., None, None], mask_sym


def _expand_for_samples(tensor: torch.Tensor | None, batch_s: int) -> torch.Tensor | None:
    if tensor is None or tensor.shape[0] == batch_s:
        return tensor
    if tensor.shape[0] != 1:
        raise ValueError(f"Cannot broadcast batch dimension {tensor.shape[0]} to {batch_s}")
    return tensor.expand(batch_s, *tensor.shape[1:])


class GraphPottsHead(nn.Module):
    """Caliby-v5 factored conditional Potts head over dynamic Decoder node and edge embeddings."""

    def __init__(
        self,
        hidden_dim: int = 192,
        edge_dim: int = 128,
        num_states: int = 20,
        k_potts: int = 24,
        num_factors: int = 20,
        init_scale: float = 0.1,
        dropout: float = 0.0,
        symmetric_J: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_states = num_states
        self.k_potts = k_potts
        self.num_factors = num_factors
        self.symmetric_J = symmetric_J

        self.log_scale = nn.Parameter(torch.tensor([math.log(init_scale)], dtype=torch.float32))
        self.edge_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, edge_dim),
            nn.LayerNorm(edge_dim),
            nn.SiLU(),
        )
        self.W_h = nn.Linear(hidden_dim, num_states, bias=True)
        self.W_J_left = nn.Linear(edge_dim, num_states * num_factors, bias=True)
        self.W_J_right = nn.Linear(edge_dim, num_factors * num_states, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_V: torch.Tensor,
        h_E: torch.Tensor,
        E_idx: torch.Tensor,
        mask_i: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        autocast_off = (
            torch.amp.autocast(device_type=h_V.device.type, enabled=False)
            if h_V.device.type == "cuda"
            else nullcontext()
        )
        with autocast_off:
            hv = self.dropout(h_V.float())
            he = h_E.float()
            mf = mask_i.float()

            k_p = min(self.k_potts, E_idx.shape[-1])
            E_idx_p = E_idx[:, :, :k_p]
            h_E_p = he[:, :, :k_p]

            h_V_j = gather_nodes(hv, E_idx_p)
            h_V_i = hv.unsqueeze(2).expand_as(h_V_j)
            pair_h = self.dropout(self.edge_proj(torch.cat([h_V_i, h_V_j, h_E_p], dim=-1)))

            scale = torch.exp(self.log_scale.clamp(-10.0, 10.0))
            h = scale * mf.unsqueeze(-1) * self.W_h(hv)
            h = (h - h.mean(-1, keepdim=True)) * mf.unsqueeze(-1)

            b, l, k, _ = pair_h.shape
            c, f = self.num_states, self.num_factors
            J_left = self.W_J_left(pair_h).view(b, l, k, c, f)
            J_right = self.W_J_right(pair_h).view(b, l, k, f, c)
            J = scale * torch.matmul(J_left, J_right)
            J = self.dropout(J)
            J = J - J.mean(-1, keepdim=True) - J.mean(-2, keepdim=True) + J.mean((-1, -2), keepdim=True)

            if self.symmetric_J:
                J, mask_ij = symmetrize_potts_couplings(J, E_idx_p, mf, None)
            else:
                ii = torch.arange(l, device=E_idx.device)[None, :, None]
                b_idx = torch.arange(b, device=E_idx.device)[:, None, None]
                nbr_present = (mf > 0.5)[b_idx[:, :, 0].expand(b, l)[:, :, None], E_idx_p]
                mask_ij = ((E_idx_p != ii) & (mf[:, :, None] > 0.5) & nbr_present).to(J.dtype)
                J = J * mask_ij[..., None, None]

            return {
                "h": h,
                "J": J,
                "edge_idx": E_idx_p,
                "mask_i": mf,
                "mask_ij": mask_ij,
            }


def compute_potts_energy(
    S: torch.Tensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.Tensor,
    mask_i: torch.Tensor | None = None,
    mask_ij: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Potts total energy `U` [B] (lower = more favorable) and site conditionals `U_i` [B, L, C]."""
    batch_s = S.shape[0]
    c = h.shape[-1]
    h = _expand_for_samples(h, batch_s)
    J = _expand_for_samples(J, batch_s)
    edge_idx = _expand_for_samples(edge_idx, batch_s)
    mask_i = _expand_for_samples(mask_i, batch_s)
    mask_ij = _expand_for_samples(mask_ij, batch_s)

    S_valid = (S >= 0) & (S < c)
    S_safe = S.clamp(0, c - 1)
    b_idx = torch.arange(batch_s, device=S.device)[:, None, None]
    S_j = S_safe[b_idx, edge_idx]
    S_j_valid = S_valid[b_idx, edge_idx]

    h_eff = h * mask_i[..., None] if mask_i is not None else h
    eff_e = S_j_valid.to(J.dtype)
    if mask_ij is not None:
        eff_e = eff_e * mask_ij
    if mask_i is not None:
        eff_e = eff_e * mask_i[..., None]

    J_ij = torch.gather(J, -1, S_j[..., None, None].expand(-1, -1, -1, c, 1)).squeeze(-1)
    J_i = (J_ij * eff_e[..., None]).sum(2)
    U_i = h_eff + J_i

    node_active = S_valid.to(U_i.dtype)
    if mask_i is not None:
        node_active = node_active * mask_i
    e_site = (torch.gather(U_i, -1, S_safe[..., None]).squeeze(-1) - 0.5 * torch.gather(J_i, -1, S_safe[..., None]).squeeze(-1))
    U = (e_site * node_active).sum(-1)
    return U, U_i


def potts_pseudolikelihood(
    S: torch.Tensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.Tensor,
    mask_i: torch.Tensor | None = None,
    mask_ij: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return site log-pseudolikelihoods `log P(s_i | S_{-i}, X)` with shape `[B, L, C]`."""
    _, U_i = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i, mask_ij=mask_ij)
    return F.log_softmax(-U_i, dim=-1)


def potts_composite_loss(
    S: torch.Tensor,
    potts_aux: dict[str, torch.Tensor],
    masked_nodes: torch.Tensor,
    *,
    shell: torch.Tensor | None = None,
    pocket_weight: float = 1.0,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Caliby-v5 Pairwise Composite Pseudo-Log-Likelihood restricted to edges touching masked nodes."""
    h = potts_aux["h"]
    J = potts_aux["J"]
    edge_idx = potts_aux["edge_idx"]
    mask_i = potts_aux["mask_i"]
    mask_ij = potts_aux["mask_ij"]

    b, l, k, c, _ = J.shape
    device = S.device
    b_idx = torch.arange(b, device=device)[:, None, None]

    valid_tok = (S >= 0) & (S < c)
    valid_node = (mask_i > 0.5) & valid_tok
    valid_nbr = valid_node[b_idx, edge_idx]
    edge_mask = (mask_ij > 0.5) & valid_node[:, :, None] & valid_nbr

    m_i = masked_nodes.bool() & valid_node
    m_j = m_i[b_idx, edge_idx]
    eval_edge = edge_mask & (m_i[:, :, None] | m_j)
    if not bool(eval_edge.any()):
        return (h.sum() + J.sum()) * 0.0

    S_safe = S.clamp(0, c - 1)
    S_j = S_safe[b_idx, edge_idx]
    J_eff = J * edge_mask[..., None, None].to(J.dtype)

    J_clamp_j = torch.gather(J_eff, -1, S_j[..., None, None].expand(-1, -1, -1, c, 1)).squeeze(-1)
    J_clamp_i = torch.gather(J_eff, -2, S_safe[:, :, None, None, None].expand(-1, -1, k, 1, c))

    r_i = h + J_clamp_j.sum(2)
    r_j = r_i[b_idx, edge_idx]

    logits_ij = (r_i[:, :, None, :, None] - J_clamp_j.unsqueeze(-1)) + (r_j[:, :, :, None, :] - J_clamp_i) + J_eff
    logp_flat = F.log_softmax(-logits_ij.view(b, l, k, c * c), dim=-1)
    target_pair = S_safe[:, :, None] * c + S_j
    logp_ij = torch.gather(logp_flat, -1, target_pair.unsqueeze(-1)).squeeze(-1)

    if label_smoothing > 0.0:
        num_bins = float(c * c)
        p_no_smooth = (1.0 - label_smoothing) ** 2
        p_bg = (1.0 - p_no_smooth) / (num_bins - 1.0)
        p_fg = p_no_smooth - p_bg
        logp_ij = p_fg * logp_ij + p_bg * logp_flat.sum(-1)

    w_edge = eval_edge.to(J.dtype)
    if shell is not None and pocket_weight != 1.0:
        sh_i = shell.bool() & valid_node
        sh_j = sh_i[b_idx, edge_idx]
        w_edge = torch.where(sh_i[:, :, None] | sh_j, w_edge.new_tensor(float(pocket_weight)), w_edge) * eval_edge.to(J.dtype)

    # Factor 0.5 places joint 2-site NLL on a per-residue nat scale comparable to unary CE.
    return (-0.5 * logp_ij * w_edge).sum() / w_edge.sum().clamp_min(1e-6)


@torch.no_grad()
def sample_potts_dlmc(
    potts_aux: dict[str, torch.Tensor],
    S_init: torch.Tensor,
    mutable_mask: torch.Tensor,
    *,
    temperature: torch.Tensor | float,
    num_sweeps: int = 20,
    temperature_init: float = 1.0,
    annealing_fraction: float = 0.75,
    dt: float = 0.1,
    generator: torch.Generator | None = None,
    active_nodes: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample/refine sequences in parallel via Caliby-v5 Discrete Langevin Monte Carlo (DLMC)."""
    batch_s, length = S_init.shape
    device = S_init.device
    h = potts_aux["h"]
    J = potts_aux["J"]
    edge_idx = potts_aux["edge_idx"]
    mask_i = potts_aux["mask_i"]
    mask_ij = potts_aux["mask_ij"]
    c = h.shape[-1]

    S = S_init.clone()
    mut = mutable_mask.bool()
    if not bool(mut.any()):
        U, _ = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i, mask_ij=mask_ij)
        return S, U

    if torch.is_tensor(temperature):
        T_final = temperature.to(device=device, dtype=torch.float32)
        while T_final.dim() < 3:
            T_final = T_final.unsqueeze(-1)
        if T_final.shape[0] == 1 and batch_s > 1:
            T_final = T_final.expand(batch_s, -1, -1)
    else:
        T_final = torch.full((batch_s, length, 1), float(temperature), device=device, dtype=torch.float32)
    T_final = T_final.clamp_min(1e-3)
    T_init = torch.full_like(T_final, max(float(temperature_init), 1e-3))

    mask_i_eff = _expand_for_samples(mask_i, batch_s)
    mask_ij_eff = _expand_for_samples(mask_ij, batch_s)
    if active_nodes is not None:
        act = active_nodes.bool() & (mask_i_eff > 0.5)
        edge_idx_exp = _expand_for_samples(edge_idx, batch_s)
        b_idx = torch.arange(batch_s, device=device)[:, None, None]
        act_nbr = act[b_idx, edge_idx_exp]
        mask_i_eff = act.to(mask_i_eff.dtype)
        mask_ij_eff = mask_ij_eff * (act[:, :, None] & act_nbr).to(mask_ij_eff.dtype)

    n_anneal = int(annealing_fraction * max(num_sweeps, 1))
    for step in range(max(num_sweeps, 1)):
        if n_anneal > 1 and step < n_anneal:
            alpha = step / float(n_anneal - 1)
            T_cur = T_init + alpha * (T_final - T_init)
        elif step < n_anneal:
            T_cur = T_init
        else:
            T_cur = T_final

        _, U_i = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i_eff, mask_ij=mask_ij_eff)
        logP_j = F.log_softmax(-U_i / T_cur, dim=-1)
        S_safe = S.clamp(0, c - 1)
        O = F.one_hot(S_safe, c).to(logP_j.dtype)
        logP_i = torch.gather(logP_j, -1, S_safe[..., None])
        log_Q_ij = F.logsigmoid(logP_j - logP_i)
        rate = torch.exp((log_Q_ij - logP_j).clamp_max(20.0))
        step_prob = (-torch.expm1(-dt * rate)).clamp_min(1e-12)
        P_off = (1.0 - O) * (logP_j.exp() * step_prob)
        p_flip = P_off.sum(-1, keepdim=True).clamp(0.0, 1.0 - 1e-6)
        probs = P_off + O * (1.0 - p_flip)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)

        S_prop = torch.multinomial(probs.view(-1, c), 1, generator=generator).view(batch_s, length)
        S = torch.where(mut, S_prop, S)

    U_final, _ = compute_potts_energy(S, h, J, edge_idx, mask_i=mask_i_eff, mask_ij=mask_ij_eff)
    return S, U_final


__all__ = [
    "GraphPottsHead",
    "compute_potts_energy",
    "potts_composite_loss",
    "potts_pseudolikelihood",
    "sample_potts_dlmc",
    "symmetrize_potts_couplings",
]
