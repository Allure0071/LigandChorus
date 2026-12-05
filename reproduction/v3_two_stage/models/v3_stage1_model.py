#!/usr/bin/env python3
"""LigandChorus V3 Stage-1 Base: Frozen Native ctx=25 LigandMPNN Encoder + Expanded 192d 6-Layer Parallel Graph Decoder.

Cleanly separates:
  - Frozen official LigandMPNN encoder (128d, ctx=25, 0 trainable params, compact 128d LRU-cacheable static features)
  - Trainable 192d 6-layer Clean-Residual + Zero-Init Gated EdgeUpdate parallel decoder (~3.9M params)
  - Modular hook for Stage-2 Zero-Init Shell-Gated 48-Atom Catalytic Adapter (attached cleanly in Stage 2 without altering Stage-1 weights)
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ligandchorus._vendor.model_utils import DecLayer, ProteinMPNN, cat_neighbors_nodes, gather_nodes
from ligandchorus.v2_model import EdgeUpdateLayer, virtual_cb_geometry


class LigandChorusV3Base(nn.Module):
    def __init__(
        self,
        ligandmpnn: ProteinMPNN,
        *,
        enc_dim: int = 128,
        hidden_dim: int = 192,
        num_decoder_layers: int = 6,
        use_vcb: bool = True,
        use_edge_update: bool = True,
        decoder_dropout: float = 0.0,
        shell_cb_cutoff: float = 6.5,
        shell_cos_min: float = -0.1,
        shell_ca_cutoff: float = 5.0,
        grad_checkpoint_len: int = 900,
    ):
        super().__init__()
        self.ligandmpnn = ligandmpnn
        self.enc_dim = enc_dim
        self.hidden_dim = hidden_dim
        self.num_decoder_layers = num_decoder_layers
        self.num_classes = 20
        self.mask_token = 20
        self.use_vcb = use_vcb
        self.use_edge_update = use_edge_update
        self.shell_cb_cutoff = shell_cb_cutoff
        self.shell_cos_min = shell_cos_min
        self.shell_ca_cutoff = shell_ca_cutoff
        self.grad_checkpoint_len = grad_checkpoint_len

        # 100% BITWISE FROZEN official LigandMPNN encoder (native ctx=25)
        for p in self.ligandmpnn.parameters():
            p.requires_grad = False
        self.ligandmpnn.eval()

        # Trainable projection from frozen 128d encoder -> 192d decoder space
        self.enc_v_proj = nn.Sequential(nn.Linear(enc_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.enc_e_proj = nn.Sequential(nn.Linear(enc_dim, hidden_dim), nn.LayerNorm(hidden_dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.seq_embedding = nn.Embedding(21, hidden_dim)

        if use_vcb:
            self.vcb_mlp = nn.Sequential(
                nn.Linear(36, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
            )
            self.vcb_norm = nn.LayerNorm(hidden_dim)
            self.vcb_gate = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        else:
            self.vcb_mlp = None
            self.vcb_norm = None
            self.vcb_gate = None

        self.decoder_layers = nn.ModuleList(
            [DecLayer(hidden_dim, hidden_dim * 3, dropout=decoder_dropout) for _ in range(num_decoder_layers)]
        )
        self.edge_updates = (
            nn.ModuleList([EdgeUpdateLayer(hidden_dim, bottleneck=hidden_dim, zero_init=True) for _ in range(num_decoder_layers - 1)])
            if use_edge_update
            else None
        )
        self.W_out = nn.Linear(hidden_dim, self.num_classes, bias=True)

    def decoder_parameters(self):
        enc_ids = {id(p) for p in self.ligandmpnn.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in enc_ids]

    @torch.no_grad()
    def encode_static(self, feature_dict):
        """Run frozen official LigandMPNN encoder + leak-free 36d virtual-Cβ geometry (compact 128d, LRU-cacheable)."""
        self.ligandmpnn.eval()
        enc = self.ligandmpnn
        blind_f = {**feature_dict, "S": torch.full_like(feature_dict["S"], self.mask_token)}
        mask = blind_f["mask"]

        features = enc.features(blind_f, return_geometry=enc.geometry_attention)
        V, E, E_idx, Y_nodes, Y_edges, Y_m = features[:6]
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = enc.W_e(E)

        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in enc.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend, None)

        def _ctx_block(hv_c, v_c, yn_c, ye_c, ym_c, m_c):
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
        if L > 1024:
            chunks = []
            for s0 in range(0, L, 512):
                s1 = min(L, s0 + 512)
                chunks.append(_ctx_block(h_V[:, s0:s1], V[:, s0:s1], Y_nodes[:, s0:s1], Y_edges[:, s0:s1], Y_m[:, s0:s1], mask[:, s0:s1]))
            h_V_C = torch.cat(chunks, dim=1)
        else:
            h_V_C = _ctx_block(h_V, V, Y_nodes, Y_edges, Y_m, mask)

        h_V = h_V + enc.V_C_norm(h_V_C)
        geom_feats, shell = virtual_cb_geometry(
            blind_f,
            cb_cutoff=self.shell_cb_cutoff,
            cos_min=self.shell_cos_min,
            ca_cutoff=self.shell_ca_cutoff,
        )
        return h_V, h_E, E_idx, geom_feats, shell

    def apply_vcb(self, static_encoded):
        """Project compact 128d static features into trainable 192d decoder space."""
        h_V_128, h_E_128, E_idx, geom_feats, shell = static_encoded
        h_V = self.enc_v_proj(h_V_128)
        h_E = self.enc_e_proj(h_E_128)
        vcb_emb = self.vcb_norm(self.vcb_mlp(geom_feats)) if self.use_vcb else None
        return h_V, h_E, E_idx, vcb_emb, shell

    def encode(self, feature_dict):
        return self.apply_vcb(self.encode_static(feature_dict))

    def decode(self, encoded, mask, noisy_sequence, t):
        h_V, h_E, E_idx, vcb_emb, shell = encoded
        B, L = noisy_sequence.shape
        t_emb = self.time_embedding(t.unsqueeze(-1)).unsqueeze(1).expand(B, L, -1)
        h_S = self.seq_embedding(noisy_sequence)
        h_V = h_V + t_emb
        if vcb_emb is not None:
            h_V = h_V + self.vcb_gate * (vcb_emb * shell.unsqueeze(-1).to(vcb_emb.dtype))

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
        inside: float = 0.28,
        outside: float = 0.43,
        rounds: int = 3,
        refine_rounds: int = 1,
        remask_frac: float = 0.20,
        shell_bonus: float = 0.0,
        seed: int = 0,
    ):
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

        temp = torch.where(shell[0], inside, outside)[None, :, None]
        priority_bonus = shell.float() * shell_bonus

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


def build_v3_stage1_model(device, encoder_weights_path, **kwargs):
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
    ckpt = torch.load(encoder_weights_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    encoder.load_state_dict(state, strict=True)
    return LigandChorusV3Base(encoder, **kwargs).to(device)
