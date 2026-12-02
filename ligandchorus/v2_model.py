"""LigandChorus V2.2: Clean-residual virtual-Cβ + zero-init gated edge-update parallel decoder."""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ._vendor.model_utils import DecLayer, ProteinMPNN, cat_neighbors_nodes, gather_nodes


def virtual_cb_geometry(feature_dict, *, cb_cutoff=6.5, cos_min=-0.1, ca_cutoff=5.0):
    """Compute leak-free backbone virtual-Cβ geometry and directional active shell mask.

    Uses only backbone (N, Cα, C) coordinates and supplied context atoms Y/Y_m.
    Returns:
        geom_feats: [B, L, 36] float32 (zeroed where no valid context atoms exist)
        shell:      [B, L] bool (True for ligand-facing shell residues)
    """
    X = feature_dict["X"]       # [B, L, 4, 3] (N, CA, C, O)
    Y = feature_dict["Y"]       # [B, L, M, 3]
    Y_m = feature_dict["Y_m"]   # [B, L, M]

    N = X[:, :, 0, :]
    CA = X[:, :, 1, :]
    C = X[:, :, 2, :]
    b = CA - N
    c = C - CA
    a = torch.cross(b, c, dim=-1)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
    u = cb - CA
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    has_lig = (Y_m.sum(dim=-1) > 0.5).float()  # [B, L]

    ca_diff = Y - CA.unsqueeze(2)
    d_ca_all = ca_diff.norm(dim=-1) + (1.0 - Y_m) * 1e6
    d_ca = d_ca_all.min(dim=-1).values

    cb_diff = Y - cb.unsqueeze(2)
    d_cb_all = cb_diff.norm(dim=-1) + (1.0 - Y_m) * 1e6
    d_cb, nearest_idx = d_cb_all.min(dim=-1)

    nearest_y = torch.gather(
        Y, 2, nearest_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)
    ).squeeze(2)
    to_lig = nearest_y - CA
    to_lig_u = to_lig / to_lig.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cos_theta = (u * to_lig_u).sum(dim=-1) * has_lig

    d_ca_clamped = torch.where(has_lig > 0.5, d_ca.clamp(0.0, 20.0), torch.full_like(d_ca, 20.0))
    d_cb_clamped = torch.where(has_lig > 0.5, d_cb.clamp(0.0, 20.0), torch.full_like(d_cb, 20.0))

    centers = torch.linspace(1.0, 16.0, 16, device=X.device, dtype=X.dtype)
    sigma = 1.25
    rbf_cb = torch.exp(-0.5 * ((d_cb_clamped.unsqueeze(-1) - centers) / sigma) ** 2)
    rbf_ca = torch.exp(-0.5 * ((d_ca_clamped.unsqueeze(-1) - centers) / sigma) ** 2)

    n_lig_5 = torch.log1p(((d_cb_all < 5.0) & (Y_m > 0.5)).float().sum(dim=-1))
    n_lig_8 = torch.log1p(((d_cb_all < 8.0) & (Y_m > 0.5)).float().sum(dim=-1))

    scalars = torch.stack([cos_theta, n_lig_5, n_lig_8, has_lig], dim=-1)
    geom_feats = torch.cat([rbf_cb, rbf_ca, scalars], dim=-1) * has_lig.unsqueeze(-1)

    shell = (has_lig > 0.5) & (((d_cb < cb_cutoff) & (cos_theta > cos_min)) | (d_ca < ca_cutoff))
    return geom_feats, shell


class EdgeUpdateLayer(nn.Module):
    """Lightweight residual edge update for polar/charged sidechain coupling."""

    def __init__(self, hidden_dim: int, bottleneck: int = 128, zero_init: bool = False):
        super().__init__()
        self.zero_init = zero_init
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Parameter(torch.zeros(1, 1, 1, hidden_dim)) if zero_init else None

    def forward(self, h_V, h_E, E_idx, mask):
        h_V_j = gather_nodes(h_V, E_idx)
        h_V_i = h_V.unsqueeze(2).expand_as(h_V_j)
        dh = self.mlp(torch.cat([h_V_i, h_V_j, h_E], dim=-1))
        if self.zero_init:
            return (h_E + self.gate * self.norm(dh)) * mask[:, :, None, None]
        return self.norm(h_E + dh) * mask[:, :, None, None]


class LigandChorusV2(nn.Module):
    """V2/V2.1/V2.2 enzyme-aware parallel sequence designer with modular ablation switches.

    Key V2.2 clean-residual defaults informed by V2.1-Pilot (40k) root-cause diagnosis:
      - unfreeze_encoder=False: preserve frozen official LigandMPNN encoder (66.67%+ LOO).
      - clean_residual=True: drop self_seq_norm and self h_S injection (prevents diluting
        frozen h_V on nonenzymes/scaffold and removes remask identity shortcut); inject
        virtual-Cβ geometry through a zero-initialized channel gate masked to shell residues
        only, and zero-init gate EdgeUpdateLayer residuals.
      - decoder_dropout=0.0: match V1 clean capacity on 57.7k structures.
    """

    def __init__(
        self,
        ligandmpnn: ProteinMPNN,
        *,
        hidden_dim: int = 128,
        num_decoder_layers: int = 4,
        use_vcb: bool = True,
        unfreeze_encoder: bool = False,
        use_edge_update: bool = True,
        clean_residual: bool = True,
        decoder_dropout: float = 0.0,
        shell_cb_cutoff: float = 6.5,
        shell_cos_min: float = -0.1,
        shell_ca_cutoff: float = 5.0,
        grad_checkpoint_len: int = 1200,
    ):
        super().__init__()
        self.ligandmpnn = ligandmpnn
        self.hidden_dim = hidden_dim
        self.num_classes = 20
        self.mask_token = 20
        self.use_vcb = use_vcb
        self.unfreeze_encoder = unfreeze_encoder
        self.use_edge_update = use_edge_update
        self.clean_residual = clean_residual
        self.decoder_dropout = decoder_dropout
        self.shell_cb_cutoff = shell_cb_cutoff
        self.shell_cos_min = shell_cos_min
        self.shell_ca_cutoff = shell_ca_cutoff
        self.grad_checkpoint_len = grad_checkpoint_len

        for p in self.ligandmpnn.parameters():
            p.requires_grad = False
        if unfreeze_encoder:
            encoder_modules = [
                self.ligandmpnn.W_e,
                self.ligandmpnn.W_v,
                self.ligandmpnn.W_c,
                self.ligandmpnn.W_nodes_y,
                self.ligandmpnn.W_edges_y,
                self.ligandmpnn.encoder_layers,
                self.ligandmpnn.y_context_encoder_layers,
                self.ligandmpnn.context_encoder_layers,
                self.ligandmpnn.V_C,
                self.ligandmpnn.V_C_norm,
            ]
            for mod in encoder_modules:
                for p in mod.parameters():
                    p.requires_grad = True

        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.seq_embedding = nn.Embedding(21, hidden_dim)
        self.self_seq_norm = None if clean_residual else nn.LayerNorm(hidden_dim)

        if use_vcb:
            self.vcb_mlp = nn.Sequential(
                nn.Linear(36, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
            )
            self.vcb_norm = nn.LayerNorm(hidden_dim)
            self.vcb_gate = nn.Parameter(torch.zeros(1, 1, hidden_dim)) if clean_residual else None
        else:
            self.vcb_mlp = None
            self.vcb_norm = None
            self.vcb_gate = None

        self.decoder_layers = nn.ModuleList(
            [DecLayer(hidden_dim, hidden_dim * 3, dropout=decoder_dropout) for _ in range(num_decoder_layers)]
        )
        self.edge_updates = (
            nn.ModuleList([EdgeUpdateLayer(hidden_dim, zero_init=clean_residual) for _ in range(num_decoder_layers - 1)])
            if use_edge_update
            else None
        )
        self.W_out = nn.Linear(hidden_dim, self.num_classes, bias=True)

    def encoder_parameters(self):
        return [p for p in self.ligandmpnn.parameters() if p.requires_grad]

    def decoder_parameters(self):
        enc_ids = {id(p) for p in self.ligandmpnn.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in enc_ids]

    def _encode_ligandmpnn(self, feature_dict, use_ckpt: bool):
        enc = self.ligandmpnn
        mask = feature_dict["mask"]
        with torch.no_grad():
            features = enc.features(feature_dict, return_geometry=enc.geometry_attention)
        V, E, E_idx, Y_nodes, Y_edges, Y_m = features[:6]
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = enc.W_e(E)

        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in enc.encoder_layers:
            if use_ckpt:
                h_V, h_E = checkpoint(
                    lambda hv, he, l=layer: l(hv, he, E_idx, mask, mask_attend, None),
                    h_V, h_E, use_reentrant=False,
                )
            else:
                h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend, None)

        def _context_block(hv_c, v_c, yn_c, ye_c, ym_c, m_c):
            h_e_ctx = enc.W_v(v_c)
            h_vc = enc.W_c(hv_c)
            ym_e = ym_c[:, :, :, None] * ym_c[:, :, None, :]
            yn = enc.W_nodes_y(yn_c)
            ye = enc.W_edges_y(ye_c)
            for i in range(len(enc.context_encoder_layers)):
                yn = enc.y_context_encoder_layers[i](yn, ye, ym_c, ym_e, None)
                h_vc = enc.context_encoder_layers[i](
                    h_vc, torch.cat([h_e_ctx, yn], -1), m_c, ym_c, None
                )
            return enc.V_C(h_vc)

        L = h_V.shape[1]
        if L > self.grad_checkpoint_len:
            chunks = []
            chunk_L = 512
            for s0 in range(0, L, chunk_L):
                s1 = min(L, s0 + chunk_L)
                args_c = (
                    h_V[:, s0:s1],
                    V[:, s0:s1],
                    Y_nodes[:, s0:s1],
                    Y_edges[:, s0:s1],
                    Y_m[:, s0:s1],
                    mask[:, s0:s1],
                )
                if use_ckpt:
                    chunks.append(checkpoint(_context_block, *args_c, use_reentrant=False))
                else:
                    chunks.append(_context_block(*args_c))
            h_V_C = torch.cat(chunks, dim=1)
        else:
            h_V_C = _context_block(h_V, V, Y_nodes, Y_edges, Y_m, mask)

        h_V = h_V + enc.V_C_norm(enc.dropout(h_V_C))
        return h_V, h_E, E_idx

    def encode_static(self, feature_dict):
        """Encode backbone + ligand features and raw virtual-Cβ geometry (cacheable when encoder frozen)."""
        blind_f = {**feature_dict, "S": torch.full_like(feature_dict["S"], self.mask_token)}
        L = blind_f["mask"].shape[-1]
        use_ckpt = self.training and self.unfreeze_encoder and L > self.grad_checkpoint_len
        if self.unfreeze_encoder:
            h_V, h_E, E_idx = self._encode_ligandmpnn(blind_f, use_ckpt=use_ckpt)
        else:
            self.ligandmpnn.eval()
            with torch.no_grad():
                h_V, h_E, E_idx = self._encode_ligandmpnn(blind_f, use_ckpt=False)

        with torch.no_grad():
            geom_feats, shell = virtual_cb_geometry(
                blind_f,
                cb_cutoff=self.shell_cb_cutoff,
                cos_min=self.shell_cos_min,
                ca_cutoff=self.shell_ca_cutoff,
            )
        return h_V, h_E, E_idx, geom_feats, shell

    def apply_vcb(self, static_encoded):
        """Project cached/live raw virtual-Cβ geometry through trainable vcb_mlp."""
        h_V, h_E, E_idx, geom_feats, shell = static_encoded
        vcb_emb = self.vcb_norm(self.vcb_mlp(geom_feats)) if self.use_vcb else None
        return h_V, h_E, E_idx, vcb_emb, shell

    def encode(self, feature_dict):
        return self.apply_vcb(self.encode_static(feature_dict))

    def decode(self, encoded, mask, noisy_sequence, t):
        h_V, h_E, E_idx, vcb_emb, shell = encoded
        B, L = noisy_sequence.shape
        t_emb = self.time_embedding(t.unsqueeze(-1)).unsqueeze(1).expand(B, L, -1)
        h_S = self.seq_embedding(noisy_sequence)
        if self.clean_residual:
            h_V = h_V + t_emb
            if vcb_emb is not None:
                h_V = h_V + self.vcb_gate * (vcb_emb * shell.unsqueeze(-1).to(vcb_emb.dtype))
        else:
            h_V = self.self_seq_norm(h_V + t_emb + h_S + (vcb_emb if vcb_emb is not None else 0.0))

        use_ckpt = self.training and L > self.grad_checkpoint_len
        for idx_l, layer in enumerate(self.decoder_layers):
            if use_ckpt:
                h_V = checkpoint(
                    lambda hv, he, hs, l=layer: l(hv, cat_neighbors_nodes(hv, cat_neighbors_nodes(hs, he, E_idx), E_idx), mask),
                    h_V, h_E, h_S, use_reentrant=False,
                )
            else:
                h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
                h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
                h_V = layer(h_V, h_ESV, mask)
            if self.edge_updates is not None and idx_l < len(self.edge_updates):
                eu = self.edge_updates[idx_l]
                if use_ckpt:
                    h_E = checkpoint(
                        lambda hv, he, l=eu: l(hv, he, E_idx, mask),
                        h_V, h_E, use_reentrant=False,
                    )
                else:
                    h_E = eu(h_V, h_E, E_idx, mask)
        return self.W_out(h_V)

    @torch.inference_mode()
    def sample_v2(
        self,
        encoded,
        mask,
        design,
        *,
        samples: int = 10,
        inside: float = 0.18,
        outside: float = 0.24,
        rounds: int = 1,
        refine_rounds: int = 0,
        remask_frac: float = 0.20,
        shell_bonus: float = 0.0,
        seed: int = 0,
        ca_fallback_shell=None,
    ):
        """Scaffold-first iterative unmasking + zero-overhead logits-reusing remask polish.

        Negative shell_bonus (default -0.15) anchors confident scaffold/core residues in
        earlier rounds so ligand-facing pocket residues decode with rich neighbor context.
        Total decoder forward passes = rounds + refine_rounds (default 4 vs 12 in Pilot).
        """
        h_V, h_E, E_idx, vcb_emb, shell = encoded
        device = h_V.device
        gen = torch.Generator(device=device).manual_seed(seed)

        enc_exp = (
            h_V.expand(samples, *h_V.shape[1:]),
            h_E.expand(samples, *h_E.shape[1:]),
            E_idx.expand(samples, *E_idx.shape[1:]),
            vcb_emb.expand(samples, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
            shell.expand(samples, *shell.shape[1:]),
        )
        mask_exp = mask.expand(samples, -1)
        design_exp = design.expand(samples, -1)
        L_des = design_exp.sum(-1)

        active_shell = shell if (self.use_vcb or ca_fallback_shell is None) else ca_fallback_shell
        temp = torch.where(active_shell[0], inside, outside)[None, :, None]
        priority_bonus = active_shell.float() * shell_bonus

        state = torch.full_like(design_exp, self.mask_token, dtype=torch.long)
        last_probs = None
        for r in range(1, rounds + 1):
            known = design_exp & state.ne(self.mask_token)
            clock = known.sum(-1).float() / L_des.clamp_min(1).float()
            logits = self.decode(enc_exp, mask_exp, state, clock).float()
            probs = logits.softmax(-1)
            conf = probs.amax(-1) + priority_bonus
            pending = design_exp & ~known
            ranks = conf.masked_fill(~pending, -1e9).argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            target_known = (r * L_des + rounds - 1) // rounds
            quota = (target_known - known.sum(-1)).clamp_min(0)
            fill = pending & (ranks < quota[:, None])
            if fill.any():
                weights = (logits / temp).softmax(-1)
                state = state.clone()
                state[fill] = torch.multinomial(weights[fill], 1, generator=gen).flatten()
            last_probs = probs

        # Zero-overhead remask polish: reuse last_probs to pick lowest-confidence positions
        for _ in range(refine_rounds):
            chosen_p = last_probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
            k_remask = (L_des.float() * remask_frac).round().long().clamp_min(1)
            ranks = chosen_p.masked_fill(~design_exp, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
            to_remask = design_exp & (ranks < k_remask[:, None])
            masked_state = state.masked_fill(to_remask, self.mask_token)
            known_frac = (design_exp & ~to_remask).sum(-1).float() / L_des.clamp_min(1).float()
            logits1 = self.decode(enc_exp, mask_exp, masked_state, known_frac).float()
            weights = (logits1 / temp).softmax(-1)
            state = state.clone()
            state[to_remask] = torch.multinomial(weights[to_remask], 1, generator=gen).flatten()
            last_probs = logits1.softmax(-1)
        return state


def build_v2_model(device, **kwargs):
    encoder = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=32,
        device=device,
        atom_context_num=25,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=True,
    )
    return LigandChorusV2(encoder, **kwargs).to(device)
