#!/usr/bin/env python3
"""LigandChorus V3 Stage-2 Model: Locked Stage-1 Parallel Base + Zero-Init Shell-Gated 48-Atom Catalytic Adapter.

Strict two-stage modularity:
  - Official LigandMPNN encoder (128d, native ctx=25) remains 100% BITWISE FROZEN.
  - Stage-1 192d x 6L parallel decoder loads cleanly from stage1_last.pt.
  - Zero-initialized CatalyticShellAdapter (192d, 4 heads, 48 nearest ligand atoms) acts STRICTLY
    on active-site shell residues (shell == True), guaranteeing Step-0 bitwise identity to Stage 1
    and zero architectural interference on non-pocket scaffold residues.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from v3_stage1_model import LigandChorusV3Base, build_v3_stage1_model

ADAPTER_CTX_ATOMS = 48

# Periodic-table atomic number -> 9 catalytic chemical classes (0..8)
_ELEM_GROUP_LUT = [8] * 128
_ELEM_GROUP_LUT[6] = 0   # C
_ELEM_GROUP_LUT[7] = 1   # N
_ELEM_GROUP_LUT[8] = 2   # O
_ELEM_GROUP_LUT[15] = 3  # P (ATP/NAD/FAD/PLP phosphates)
_ELEM_GROUP_LUT[16] = 4  # S (CoA/Fe-S/thioester)
for _z in (9, 17, 35, 53):
    _ELEM_GROUP_LUT[_z] = 5  # Halogens
for _z in (12, 20, 25, 30):
    _ELEM_GROUP_LUT[_z] = 6  # Catalytic divalent metals (Mg, Ca, Mn, Zn)
for _z in (23, 24, 26, 27, 28, 29, 42, 74):
    _ELEM_GROUP_LUT[_z] = 7  # Redox transition metals (V, Cr, Fe, Co, Ni, Cu, Mo, W)


def extract_48_ligand_context(X_backbone: torch.Tensor, Y_global: torch.Tensor, Y_t_global: torch.Tensor):
    """Extract nearest 48 global ligand atoms per residue -> ([1, L, 48, 3], [1, L, 48], [1, L, 48])."""
    device = X_backbone.device
    L = X_backbone.shape[1]
    Y48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, 3, device=device, dtype=torch.float32)
    Yt48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, device=device, dtype=torch.long)
    Ym48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, device=device, dtype=torch.float32)
    if Y_global.shape[0] > 0:
        Ca = X_backbone[0, :, 1, :]
        d = torch.cdist(Ca, Y_global)
        k = min(ADAPTER_CTX_ATOMS, Y_global.shape[0])
        _, idx = torch.topk(d, k, dim=1, largest=False)
        Y48[0, :, :k] = Y_global[idx]
        Yt48[0, :, :k] = Y_t_global[idx]
        Ym48[0, :, :k] = 1.0
    return Y48, Yt48, Ym48


class CatalyticShellAdapter(nn.Module):
    """Zero-initialized, shell-gated 48-atom chemical, covalent-proximity & multi-ligand attention adapter."""

    def __init__(self, hidden_dim: int = 192, n_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.register_buffer("elem_lut", torch.tensor(_ELEM_GROUP_LUT, dtype=torch.long))
        self.register_buffer("rbf_cb_c", torch.linspace(1.0, 16.0, 16))
        self.register_buffer("rbf_ca_c", torch.linspace(2.0, 16.0, 8))

        # Per-atom feature dim: 16 (rbf_cb) + 8 (rbf_ca) + 4 (cos_theta + local_u) + 9 (elem_group) + 1 (cov_prox) = 38
        self.atom_proj = nn.Sequential(
            nn.Linear(38, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Global 48-atom pocket chemical summary dim: 12
        self.summary_proj = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        # ZERO-INITIALIZED channel gate -> Step 0 is 100% bitwise identical to Stage-1 Base!
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def forward(
        self,
        h_V: torch.Tensor,
        X: torch.Tensor,
        Y48: torch.Tensor,
        Yt48: torch.Tensor,
        Ym48: torch.Tensor,
        shell: torch.Tensor,
    ) -> torch.Tensor:
        shell_idx = shell[0].nonzero(as_tuple=False).flatten()
        if shell_idx.numel() == 0:
            return h_V

        N = X[:, shell_idx, 0, :]
        CA = X[:, shell_idx, 1, :]
        C = X[:, shell_idx, 2, :]
        Ys = Y48[:, shell_idx]
        Yts = Yt48[:, shell_idx]
        Yms = Ym48[:, shell_idx]

        b = CA - N
        c = C - CA
        a = torch.cross(b, c, dim=-1)
        cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
        u_cb = (cb - CA) / (cb - CA).norm(dim=-1, keepdim=True).clamp_min(1e-6)

        # Local orthonormal backbone frame
        e1 = (C - CA) / (C - CA).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        e2 = (N - CA) - ((N - CA) * e1).sum(dim=-1, keepdim=True) * e1
        e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        e3 = torch.cross(e1, e2, dim=-1)

        diff_ca = Ys - CA.unsqueeze(2)
        diff_cb = Ys - cb.unsqueeze(2)
        d_ca = diff_ca.norm(dim=-1).clamp(0.0, 20.0)
        d_cb = diff_cb.norm(dim=-1).clamp(0.0, 20.0)

        u_to_atom = diff_ca / diff_ca.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_theta = (u_cb.unsqueeze(2) * u_to_atom).sum(dim=-1, keepdim=True)
        loc_x = (u_to_atom * e1.unsqueeze(2)).sum(dim=-1, keepdim=True)
        loc_y = (u_to_atom * e2.unsqueeze(2)).sum(dim=-1, keepdim=True)
        loc_z = (u_to_atom * e3.unsqueeze(2)).sum(dim=-1, keepdim=True)

        rbf_cb = torch.exp(-0.5 * ((d_cb.unsqueeze(-1) - self.rbf_cb_c) / 1.25) ** 2)
        rbf_ca = torch.exp(-0.5 * ((d_ca.unsqueeze(-1) - self.rbf_ca_c) / 1.50) ** 2)

        grp = self.elem_lut[Yts.clamp(0, 127)]
        elem_1hot = F.one_hot(grp, 9).float()
        cov_prox = (((d_cb < 3.2) | (d_ca < 3.6)) & (Yms > 0.5)).float().unsqueeze(-1)

        atom_feat = torch.cat([rbf_cb, rbf_ca, cos_theta, loc_x, loc_y, loc_z, elem_1hot, cov_prox], dim=-1)
        atom_feat = atom_feat * Yms.unsqueeze(-1)
        h_a = self.atom_proj(atom_feat)

        Ns, M = h_a.shape[1], h_a.shape[2]
        h_vs = h_V[:, shell_idx]
        q = self.q_proj(h_vs).view(1, Ns, self.n_heads, 1, self.head_dim)
        k = self.k_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.v_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)
        attn_logits = (q * k).sum(dim=-1) / math.sqrt(self.head_dim)
        attn_logits = attn_logits.masked_fill(Yms[:, :, None, :] < 0.5, -1e9)
        attn_w = attn_logits.softmax(dim=-1) * (Yms[:, :, None, :] > 0.5).float()
        pooled = (attn_w.unsqueeze(-1) * v).sum(dim=3).reshape(1, Ns, self.hidden_dim)

        valid_a = (Yms > 0.5).float()
        n_0_5 = torch.log1p(((d_cb < 5.0) * valid_a).sum(dim=-1))
        n_5_9 = torch.log1p((((d_cb >= 5.0) & (d_cb < 9.0)) * valid_a).sum(dim=-1))
        n_9_14 = torch.log1p((((d_cb >= 9.0) & (d_cb < 14.0)) * valid_a).sum(dim=-1))
        n_tot = torch.log1p(valid_a.sum(dim=-1))
        n_metal_cat = torch.log1p(((grp == 6).float() * valid_a).sum(dim=-1))
        n_metal_redox = torch.log1p(((grp == 7).float() * valid_a).sum(dim=-1))
        n_phos = torch.log1p(((grp == 3).float() * valid_a).sum(dim=-1))
        n_sulf = torch.log1p(((grp == 4).float() * valid_a).sum(dim=-1))
        n_polar = torch.log1p((((grp == 1) | (grp == 2)).float() * valid_a).sum(dim=-1))
        n_cov = torch.log1p(cov_prox.squeeze(-1).sum(dim=-1))

        w_sum = valid_a.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_y = (Ys * valid_a.unsqueeze(-1)).sum(dim=2, keepdim=True) / w_sum.unsqueeze(-1)
        spread = (((Ys - mean_y).pow(2).sum(dim=-1) * valid_a).sum(dim=-1) / w_sum.squeeze(-1)).sqrt().clamp(0.0, 25.0) / 10.0
        min_metal_d = torch.where(((grp == 6) | (grp == 7)) & (Yms > 0.5), d_cb, torch.full_like(d_cb, 20.0)).min(dim=-1).values / 10.0

        summary = torch.stack(
            [n_0_5, n_5_9, n_9_14, n_tot, n_metal_cat, n_metal_redox, n_phos, n_sulf, n_polar, n_cov, spread, min_metal_d],
            dim=-1,
        )
        h_sum = self.summary_proj(summary)
        delta = self.norm(self.out_proj(torch.cat([pooled, h_sum], dim=-1)))
        gated = self.gate * delta

        out = h_V.clone()
        out[:, shell_idx] = out[:, shell_idx] + gated
        return out


def encode_stage2(base_model: LigandChorusV3Base, adapter: CatalyticShellAdapter, static_enc, X: torch.Tensor, ctx48):
    """Apply trainable 192d projection + vCB + shell-gated 48-atom adapter on top of frozen 128d static features."""
    h_V, h_E, E_idx, vcb_emb, shell = base_model.apply_vcb(static_enc)
    Y48, Yt48, Ym48 = ctx48
    h_V = adapter(h_V, X, Y48, Yt48, Ym48, shell)
    return h_V, h_E, E_idx, vcb_emb, shell


def build_v3_stage2_from_stage1(device, encoder_weights_path, stage1_ckpt_path, *, hidden_dim: int = 192, num_decoder_layers: int = 6):
    base = build_v3_stage1_model(
        device, encoder_weights_path,
        enc_dim=128, hidden_dim=hidden_dim, num_decoder_layers=num_decoder_layers,
        use_vcb=True, use_edge_update=True, decoder_dropout=0.0,
    )
    sd = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=True)
    base.load_state_dict(sd, strict=True)
    for p in base.ligandmpnn.parameters():
        p.requires_grad = False
    base.ligandmpnn.eval()
    adapter = CatalyticShellAdapter(hidden_dim=hidden_dim, n_heads=4).to(device)
    return base, adapter
