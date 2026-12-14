"""LigandChorus V3 Two-Stage & Stage-3 M5 Unified Architecture.

Architecture:
  - Frozen official LigandMPNN encoder (128d, native ctx=25, 0 trainable params).
  - Stage 1 (`LigandChorusV3Base`): 192d x 6L Clean-Residual + Zero-Init Gated EdgeUpdate
    parallel graph decoder (3,992,852 trainable params).
  - Stage 2 (`CatalyticShellAdapter`): Zero-initialized, shell-gated 48-atom chemical,
    covalent-proximity & multi-ligand attention adapter (306,240 params), active strictly
    on `shell == True` active-site residues (Step-0 bitwise identical to Stage 1).
  - `LigandChorusV3`: Unified module wrapping `base` + optional `adapter` with native
    BF16 inference, GRPO/DPO duck-typing, and bitwise encoder-freeze verification.
"""

from contextlib import nullcontext
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .._vendor.model_utils import DecLayer, ProteinMPNN, cat_neighbors_nodes, gather_nodes
from ..data.features import ADAPTER_CTX_ATOMS, extract_48_ligand_context
from ..v2_model import EdgeUpdateLayer, virtual_cb_geometry
from .pairwise import PairHead
from .potts import GraphPottsHead, sample_potts_dlmc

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


class LigandChorusV3Base(nn.Module):
    """V3 Stage-1 Base: Frozen native ctx=25 LigandMPNN encoder + 192d x 6L parallel decoder."""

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
        use_potts: bool = False,
        k_potts: int = 24,
        potts_factors: int = 20,
        potts_edge_dim: int = 128,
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

        for p in self.ligandmpnn.parameters():
            p.requires_grad = False
        self.ligandmpnn.eval()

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
            nn.ModuleList(
                [EdgeUpdateLayer(hidden_dim, bottleneck=hidden_dim, zero_init=True) for _ in range(num_decoder_layers - 1)]
            )
            if use_edge_update
            else None
        )
        self.W_out = nn.Linear(hidden_dim, self.num_classes, bias=True)
        self.potts_head = (
            GraphPottsHead(
                hidden_dim=hidden_dim,
                edge_dim=potts_edge_dim,
                num_states=self.num_classes,
                k_potts=k_potts,
                num_factors=potts_factors,
                dropout=decoder_dropout,
            )
            if use_potts
            else None
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.ligandmpnn.eval()
        return self

    def decoder_parameters(self):
        enc_ids = {id(p) for p in self.ligandmpnn.parameters()}
        potts_ids = {id(p) for p in self.potts_head.parameters()} if self.potts_head is not None else set()
        return [p for p in self.parameters() if p.requires_grad and id(p) not in enc_ids and id(p) not in potts_ids]

    def potts_parameters(self):
        return list(self.potts_head.parameters()) if self.potts_head is not None else []

    def potts_config(self) -> dict[str, int] | None:
        if self.potts_head is None:
            return None
        return {
            "k_potts": self.potts_head.k_potts,
            "num_factors": self.potts_head.num_factors,
            "edge_dim": self.potts_head.edge_dim,
        }

    @torch.no_grad()
    def encode_static(self, feature_dict: dict):
        """Run frozen official LigandMPNN encoder + leak-free 36d virtual-Cb geometry."""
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
            chunks = [
                _ctx_block(
                    h_V[:, s0 : min(L, s0 + 512)],
                    V[:, s0 : min(L, s0 + 512)],
                    Y_nodes[:, s0 : min(L, s0 + 512)],
                    Y_edges[:, s0 : min(L, s0 + 512)],
                    Y_m[:, s0 : min(L, s0 + 512)],
                    mask[:, s0 : min(L, s0 + 512)],
                )
                for s0 in range(0, L, 512)
            ]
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

    def encode(self, feature_dict: dict):
        return self.apply_vcb(self.encode_static(feature_dict))

    def decode(
        self,
        encoded,
        mask: torch.Tensor,
        noisy_sequence: torch.Tensor,
        t: torch.Tensor,
        *,
        return_potts: bool = False,
        adapter=None,
    ):
        h_V, h_E, E_idx, vcb_emb, shell = encoded[:5]
        adapter_cache = encoded[5] if len(encoded) > 5 else None
        reuse_map = (
            {layer_i: tap_i + 1 for tap_i, layer_i in enumerate(adapter.reuse_layers)}
            if (adapter is not None and adapter_cache is not None and getattr(adapter, "reuse_layers", ()))
            else {}
        )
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
            if idx_l in reuse_map:
                h_V = adapter.apply_from_cache(h_V, adapter_cache, tap_idx=reuse_map[idx_l])
            if self.edge_updates is not None and idx_l < len(self.edge_updates):
                eu = self.edge_updates[idx_l]
                if use_ckpt:
                    h_E = checkpoint(
                        lambda hv, he, l=eu: l(hv, he, E_idx, mask),
                        h_V, h_E, use_reentrant=False,
                    )
                else:
                    h_E = eu(h_V, h_E, E_idx, mask)
        logits = self.W_out(h_V)
        if not return_potts:
            return logits
        if self.potts_head is None:
            raise RuntimeError("return_potts=True requires use_potts=True on LigandChorusV3Base")
        return logits, self.potts_head(h_V, h_E, E_idx, mask)

    @torch.inference_mode()
    def sample_v2(
        self,
        encoded,
        mask: torch.Tensor,
        design: torch.Tensor,
        *,
        samples: int = 10,
        inside: float = 0.22,
        outside: float = 0.32,
        rounds: int = 8,
        refine_rounds: int = 2,
        remask_frac: float = 0.20,
        shell_bonus: float = -0.15,
        seed: int = 0,
        use_bf16: bool = False,
        fixed_tokens: torch.Tensor | None = None,
        pair_head: PairHead | None = None,
        pair_mode: str = "joint",
        use_potts: bool = False,
        potts_sweeps: int = 20,
        potts_dt: float = 0.1,
        potts_temp_init: float = 1.0,
        adapter=None,
    ) -> torch.Tensor:
        """Iterative parallel unmasking + confidence-guided remask polish (optional BF16, Inpainting, and Scheme E Potts)."""
        if pair_mode not in ("joint", "marginal"):
            raise ValueError("pair_mode must be joint or marginal")
        if use_potts and pair_head is not None:
            raise ValueError("Cannot combine pair_head and use_potts in sample_v2")
        if use_potts and self.potts_head is None:
            raise ValueError("use_potts=True requires a model initialized with potts_head")
        h_V, h_E, E_idx, vcb_emb, shell = encoded[:5]
        adapter_cache = encoded[5] if len(encoded) > 5 else None
        device = h_V.device
        gen = torch.Generator(device=device).manual_seed(seed)

        enc_exp = (
            h_V.expand(samples, *h_V.shape[1:]),
            h_E.expand(samples, *h_E.shape[1:]),
            E_idx.expand(samples, *E_idx.shape[1:]),
            vcb_emb.expand(samples, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
            shell.expand(samples, *shell.shape[1:]),
        )
        if adapter_cache is not None:
            enc_exp = (*enc_exp, adapter_cache)
        mask_exp = mask.expand(samples, -1)
        design_exp = design.expand(samples, -1)
        L_des = design_exp.sum(-1)
        L_mask = mask_exp.bool().sum(-1).clamp_min(1).float()

        temp = torch.where(shell[0], inside, outside)[None, :, None]
        priority_bonus = shell.float() * shell_bonus

        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else nullcontext()
        )

        state = torch.full_like(design_exp, self.mask_token, dtype=torch.long)
        fixed_mask = mask_exp.bool() & ~design_exp
        has_fixed = fixed_tokens is not None and bool(fixed_mask.any())
        if has_fixed:
            ft = fixed_tokens.to(device=device, dtype=torch.long)
            if ft.dim() == 1:
                ft = ft.unsqueeze(0)
            state = torch.where(fixed_mask, ft.expand(samples, -1), state)

        last_probs = None
        for r in range(1, rounds + 1):
            known_des = design_exp & state.ne(self.mask_token)
            if has_fixed:
                clock = (mask_exp.bool() & state.ne(self.mask_token)).sum(-1).float() / L_mask
            else:
                clock = known_des.sum(-1).float() / L_des.clamp_min(1).float()
            with amp_ctx:
                if use_potts:
                    logits_raw, potts_aux = self.decode(enc_exp, mask_exp, state, clock, return_potts=True, adapter=adapter)
                    logits = logits_raw.float()
                else:
                    logits = self.decode(enc_exp, mask_exp, state, clock, adapter=adapter).float()
            probs = logits.softmax(-1)
            conf = probs.amax(-1) + priority_bonus
            pending = design_exp & ~known_des
            ranks = conf.masked_fill(~pending, -1e9).argsort(dim=-1, descending=True, stable=True).argsort(dim=-1)
            target_known = (r * L_des + rounds - 1) // rounds
            quota = (target_known - known_des.sum(-1)).clamp_min(0)
            fill = pending & (ranks < quota[:, None])
            if fill.any():
                state = state.clone()
                if use_potts:
                    weights = (logits / temp).softmax(-1)
                    s_cur = state.clone()
                    s_cur[fill] = torch.multinomial(weights[fill], 1, generator=gen).flatten()
                    known_all = mask_exp.bool() & state.ne(self.mask_token)
                    s_cur, _ = sample_potts_dlmc(
                        potts_aux,
                        s_cur,
                        fill,
                        temperature=temp,
                        num_sweeps=potts_sweeps,
                        temperature_init=potts_temp_init,
                        dt=potts_dt,
                        generator=gen,
                        active_nodes=known_all | fill,
                    )
                    state[fill] = s_cur[fill]
                elif pair_head is None:
                    weights = (logits / temp).softmax(-1)
                    state[fill] = torch.multinomial(weights[fill], 1, generator=gen).flatten()
                else:
                    state[fill] = pair_head.draw(logits / temp, fill, encoded, gen, pair_mode)
            last_probs = probs

        for _ in range(refine_rounds):
            chosen_p = last_probs.gather(-1, state.clamp_max(19).unsqueeze(-1)).squeeze(-1)
            k_remask = (L_des.float() * remask_frac).round().long().clamp_min(1)
            ranks = chosen_p.masked_fill(~design_exp, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
            to_remask = design_exp & (ranks < k_remask[:, None])
            masked_state = state.masked_fill(to_remask, self.mask_token)
            if has_fixed:
                known_frac = (mask_exp.bool() & masked_state.ne(self.mask_token)).sum(-1).float() / L_mask
            else:
                known_frac = (design_exp & ~to_remask).sum(-1).float() / L_des.clamp_min(1).float()
            with amp_ctx:
                if use_potts:
                    logits1_raw, potts_aux1 = self.decode(enc_exp, mask_exp, masked_state, known_frac, return_potts=True, adapter=adapter)
                    logits1 = logits1_raw.float()
                else:
                    logits1 = self.decode(enc_exp, mask_exp, masked_state, known_frac, adapter=adapter).float()
            state = state.clone()
            if use_potts:
                weights = (logits1 / temp).softmax(-1)
                s_cur = masked_state.clone()
                s_cur[to_remask] = torch.multinomial(weights[to_remask], 1, generator=gen).flatten()
                s_cur, _ = sample_potts_dlmc(
                    potts_aux1,
                    s_cur,
                    to_remask,
                    temperature=temp,
                    num_sweeps=potts_sweeps,
                    temperature_init=potts_temp_init,
                    dt=potts_dt,
                    generator=gen,
                    active_nodes=mask_exp.bool(),
                )
                state[to_remask] = s_cur[to_remask]
            elif pair_head is None:
                weights = (logits1 / temp).softmax(-1)
                state[to_remask] = torch.multinomial(weights[to_remask], 1, generator=gen).flatten()
            else:
                state[to_remask] = pair_head.draw(logits1 / temp, to_remask, encoded, gen, pair_mode)
            last_probs = logits1.softmax(-1)
        return state

    @torch.inference_mode()
    def sample_potts_1shot(
        self,
        encoded,
        mask: torch.Tensor,
        design: torch.Tensor,
        *,
        samples: int = 10,
        inside: float = 0.10,
        outside: float = 0.15,
        num_sweeps: int = 200,
        temperature_init: float = 1.0,
        dt: float = 0.1,
        seed: int = 0,
        use_bf16: bool = False,
        fixed_tokens: torch.Tensor | None = None,
        adapter=None,
    ) -> torch.Tensor:
        """Scheme D (Caliby-v5 1-shot): one NN pass producing `(h, J)`, followed by DLMC sweeps."""
        if self.potts_head is None:
            raise ValueError("sample_potts_1shot requires a model initialized with use_potts=True")
        h_V, _, _, _, shell = encoded[:5]
        device = h_V.device
        gen = torch.Generator(device=device).manual_seed(seed)

        mask_1 = mask[:1].bool()
        design_1 = design[:1].bool()
        state_1 = torch.full_like(design_1, self.mask_token, dtype=torch.long)
        fixed_1 = mask_1 & ~design_1
        if fixed_tokens is not None and bool(fixed_1.any()):
            ft = fixed_tokens.to(device=device, dtype=torch.long)
            if ft.dim() == 1:
                ft = ft.unsqueeze(0)
            state_1 = torch.where(fixed_1, ft[:1], state_1)
            clock_1 = fixed_1.sum(-1).float() / mask_1.sum(-1).clamp_min(1).float()
        else:
            clock_1 = torch.zeros(1, device=device, dtype=torch.float32)

        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else nullcontext()
        )
        with amp_ctx:
            logits_1, potts_aux_1 = self.decode(encoded, mask[:1], state_1, clock_1, return_potts=True, adapter=adapter)
        logits_1 = logits_1.float()

        temp = torch.where(shell[0], inside, outside)[None, :, None]
        design_exp = design_1.expand(samples, -1)
        mask_exp = mask_1.expand(samples, -1)
        s_init = state_1.expand(samples, -1).clone()
        weights = (logits_1.expand(samples, -1, -1) / temp).softmax(-1)
        if bool(design_exp.any()):
            s_init[design_exp] = torch.multinomial(weights[design_exp], 1, generator=gen).flatten()

        s_out, _ = sample_potts_dlmc(
            potts_aux_1,
            s_init,
            design_exp,
            temperature=temp,
            num_sweeps=num_sweeps,
            temperature_init=temperature_init,
            dt=dt,
            generator=gen,
            active_nodes=mask_exp,
        )
        return s_out


class CatalyticShellAdapter(nn.Module):
    """Zero-initialized, shell-gated 48-atom chemical, covalent-proximity & multi-ligand attention adapter."""

    def __init__(self, hidden_dim: int = 192, n_heads: int = 4, reuse_layers: tuple[int, ...] = ()):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.reuse_layers = tuple(sorted({int(i) for i in reuse_layers}))
        self.register_buffer("elem_lut", torch.tensor(_ELEM_GROUP_LUT, dtype=torch.long))
        self.register_buffer("rbf_cb_c", torch.linspace(1.0, 16.0, 16))
        self.register_buffer("rbf_ca_c", torch.linspace(2.0, 16.0, 8))

        self.atom_proj = nn.Sequential(
            nn.Linear(38, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.summary_proj = nn.Sequential(
            nn.Linear(12, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        if self.reuse_layers:
            self.reuse_q_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in self.reuse_layers])
            self.reuse_gates = nn.ParameterList(
                [nn.Parameter(torch.zeros(1, 1, hidden_dim)) for _ in self.reuse_layers]
            )
        else:
            self.reuse_q_norms = None
            self.reuse_gates = None

    def config(self) -> dict | None:
        if not self.reuse_layers:
            return None
        return {"reuse_layers": list(self.reuse_layers)}

    def prepare_cache(
        self,
        X: torch.Tensor,
        Y48: torch.Tensor,
        Yt48: torch.Tensor,
        Ym48: torch.Tensor,
        shell: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute reusable ligand K/V and geometric summary cache for `shell` residues."""
        shell_idx = shell[0].nonzero(as_tuple=False).flatten()
        if shell_idx.numel() == 0:
            return {"shell_idx": shell_idx}

        N = X[:1, shell_idx, 0, :]
        CA = X[:1, shell_idx, 1, :]
        C = X[:1, shell_idx, 2, :]
        Ys = Y48[:1, shell_idx]
        Yts = Yt48[:1, shell_idx]
        Yms = Ym48[:1, shell_idx]

        b = CA - N
        c = C - CA
        a = torch.cross(b, c, dim=-1)
        cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
        u_cb = (cb - CA) / (cb - CA).norm(dim=-1, keepdim=True).clamp_min(1e-6)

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
        k = self.k_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.v_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)
        ym = (Yms > 0.5).unsqueeze(2)  # [1, Ns, 1, M]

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
        min_metal_d = torch.where(
            ((grp == 6) | (grp == 7)) & (Yms > 0.5), d_cb, torch.full_like(d_cb, 20.0)
        ).min(dim=-1).values / 10.0

        summary = torch.stack(
            [n_0_5, n_5_9, n_9_14, n_tot, n_metal_cat, n_metal_redox, n_phos, n_sulf, n_polar, n_cov, spread, min_metal_d],
            dim=-1,
        )
        h_sum = self.summary_proj(summary)
        return {"shell_idx": shell_idx, "k": k, "v": v, "ym": ym, "h_sum": h_sum}

    def apply_from_cache(self, h_V: torch.Tensor, cache: dict[str, torch.Tensor], *, tap_idx: int = 0) -> torch.Tensor:
        """Query cached ligand keys/values using arbitrary-batch `h_V` and layer-specific zero gate."""
        shell_idx = cache["shell_idx"]
        if shell_idx.numel() == 0:
            return h_V

        B = h_V.shape[0]
        Ns = int(shell_idx.numel())
        h_vs = h_V[:, shell_idx]
        if tap_idx > 0:
            h_vs = self.reuse_q_norms[tap_idx - 1](h_vs)

        q = self.q_proj(h_vs).view(B, Ns, self.n_heads, 1, self.head_dim)
        k, v, ym, h_sum = cache["k"], cache["v"], cache["ym"], cache["h_sum"]
        attn_logits = (q * k.to(q.dtype)).sum(dim=-1) / math.sqrt(self.head_dim)
        attn_logits = attn_logits.masked_fill(~ym, -1e9)
        attn_w = attn_logits.softmax(dim=-1) * ym.to(attn_logits.dtype)
        pooled = (attn_w.unsqueeze(-1) * v.to(attn_w.dtype)).sum(dim=3).reshape(B, Ns, self.hidden_dim)

        delta = self.norm(self.out_proj(torch.cat([pooled, h_sum.to(pooled.dtype).expand(B, -1, -1)], dim=-1)))
        gate = self.gate if tap_idx == 0 else self.reuse_gates[tap_idx - 1]
        gated = (gate * delta).to(h_V.dtype)

        out = h_V.clone()
        out[:, shell_idx] = out[:, shell_idx] + gated
        return out

    def forward(
        self,
        h_V: torch.Tensor,
        X: torch.Tensor,
        Y48: torch.Tensor,
        Yt48: torch.Tensor,
        Ym48: torch.Tensor,
        shell: torch.Tensor,
    ) -> torch.Tensor:
        return self.apply_from_cache(h_V, self.prepare_cache(X, Y48, Yt48, Ym48, shell), tap_idx=0)


def encode_stage2(base_model: LigandChorusV3Base, adapter: CatalyticShellAdapter, static_enc, X: torch.Tensor, ctx48):
    """Apply trainable 192d projection + vCB + shell-gated 48-atom adapter on frozen 128d static features."""
    h_V, h_E, E_idx, vcb_emb, shell = base_model.apply_vcb(static_enc)
    Y48, Yt48, Ym48 = ctx48
    if adapter.reuse_layers:
        cache = adapter.prepare_cache(X, Y48, Yt48, Ym48, shell)
        h_V = adapter.apply_from_cache(h_V, cache, tap_idx=0)
        return h_V, h_E, E_idx, vcb_emb, shell, cache
    h_V = adapter(h_V, X, Y48, Yt48, Ym48, shell)
    return h_V, h_E, E_idx, vcb_emb, shell


class LigandChorusV3(nn.Module):
    """Unified V3 model supporting Stage-1 (`adapter=None`) and Stage-2/M5 (`adapter!=None`).

    Duck-type compatible with `ligandchorus.post_training.grpo`, `qm_dpo`, and `infer`.
    """

    def __init__(self, base: LigandChorusV3Base, adapter: CatalyticShellAdapter | None = None):
        super().__init__()
        if adapter is not None and adapter.reuse_layers:
            bad = [i for i in adapter.reuse_layers if i < 0 or i >= base.num_decoder_layers]
            if bad:
                raise ValueError(f"reuse_layers {bad} out of range for {base.num_decoder_layers} decoder layers")
        self.base = base
        self.adapter = adapter
        self.mask_token = base.mask_token

    @property
    def ligandmpnn(self) -> ProteinMPNN:
        return self.base.ligandmpnn

    @property
    def has_adapter(self) -> bool:
        return self.adapter is not None

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.ligandmpnn.eval()
        return self

    def decoder_parameters(self):
        return self.base.decoder_parameters()

    def potts_parameters(self):
        return self.base.potts_parameters()

    @property
    def has_potts(self) -> bool:
        return self.base.potts_head is not None

    def adapter_parameters(self):
        return list(self.adapter.parameters()) if self.adapter is not None else []

    def encode_static(self, feature_dict: dict):
        return self.base.encode_static(feature_dict)

    def encode_from_static(self, static_enc, X: torch.Tensor, ctx48=None):
        if self.adapter is None:
            return self.base.apply_vcb(static_enc)
        return encode_stage2(self.base, self.adapter, static_enc, X, ctx48)

    def encode(self, feature_dict: dict, ctx48=None):
        st = self.base.encode_static(feature_dict)
        if self.adapter is None:
            return self.base.apply_vcb(st)
        c48 = ctx48 if ctx48 is not None else feature_dict.get("_ctx48")
        if c48 is None:
            # Fallback to 25-atom context in feature_dict padded to 48 atoms
            Y_25, Yt_25, Ym_25 = feature_dict["Y"], feature_dict["Y_t"], feature_dict["Y_m"]
            pad = ADAPTER_CTX_ATOMS - Y_25.shape[2]
            if pad > 0:
                c48 = (
                    F.pad(Y_25, (0, 0, 0, pad)),
                    F.pad(Yt_25, (0, pad)),
                    F.pad(Ym_25, (0, pad)),
                )
            else:
                c48 = (Y_25[:, :, :ADAPTER_CTX_ATOMS], Yt_25[:, :, :ADAPTER_CTX_ATOMS], Ym_25[:, :, :ADAPTER_CTX_ATOMS])
        return encode_stage2(self.base, self.adapter, st, feature_dict["X"], c48)

    def decode(
        self,
        encoded,
        mask: torch.Tensor,
        noisy_sequence: torch.Tensor,
        t: torch.Tensor,
        *,
        return_potts: bool = False,
    ):
        return self.base.decode(encoded, mask, noisy_sequence, t, return_potts=return_potts, adapter=self.adapter)

    @torch.inference_mode()
    def sample_v2(self, encoded, mask: torch.Tensor, design: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.base.sample_v2(encoded, mask, design, adapter=self.adapter, **kwargs)

    @torch.inference_mode()
    def sample_potts_1shot(self, encoded, mask: torch.Tensor, design: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.base.sample_potts_1shot(encoded, mask, design, adapter=self.adapter, **kwargs)

    def save_checkpoint(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        model_sd = {k: v.detach().cpu() for k, v in self.base.state_dict().items()}
        potts_cfg = self.base.potts_config()
        if self.adapter is None:
            if potts_cfg is None:
                torch.save(model_sd, out)
            else:
                torch.save({"model": model_sd, "potts_cfg": potts_cfg}, out)
        else:
            ad_sd = {k: v.detach().cpu() for k, v in self.adapter.state_dict().items()}
            payload = {"model": model_sd, "adapter": ad_sd}
            if potts_cfg is not None:
                payload["potts_cfg"] = potts_cfg
            adapter_cfg = self.adapter.config()
            if adapter_cfg is not None:
                payload["adapter_cfg"] = adapter_cfg
            torch.save(payload, out)
        return out


def _build_frozen_ligandmpnn(device, encoder_weights_path: str | Path | None = None) -> ProteinMPNN:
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
    if encoder_weights_path is not None:
        ckpt = torch.load(encoder_weights_path, map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        encoder.load_state_dict(state, strict=True)
    return encoder


def build_v3_stage1_model(device, encoder_weights_path: str | Path | None = None, **kwargs) -> LigandChorusV3Base:
    encoder = _build_frozen_ligandmpnn(device, encoder_weights_path)
    return LigandChorusV3Base(encoder, **kwargs).to(device)


def build_v3_stage2_model(
    device,
    encoder_weights_path: str | Path | None = None,
    stage1_ckpt_path: str | Path | None = None,
    *,
    hidden_dim: int = 192,
    num_decoder_layers: int = 6,
    n_heads: int = 4,
    use_potts: bool = False,
    k_potts: int = 24,
    potts_factors: int = 20,
    potts_edge_dim: int = 128,
    adapter_reuse_layers: tuple[int, ...] = (),
) -> LigandChorusV3:
    """Build a unified Stage-2 / M5 `LigandChorusV3` model (optionally initialized from Stage-1)."""
    base = build_v3_stage1_model(
        device,
        encoder_weights_path,
        enc_dim=128,
        hidden_dim=hidden_dim,
        num_decoder_layers=num_decoder_layers,
        use_vcb=True,
        use_edge_update=True,
        decoder_dropout=0.0,
        use_potts=use_potts,
        k_potts=k_potts,
        potts_factors=potts_factors,
        potts_edge_dim=potts_edge_dim,
    )
    if stage1_ckpt_path is not None:
        sd = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=True)
        if use_potts:
            res = base.load_state_dict(sd, strict=False)
            if res.unexpected_keys or any(not k.startswith("potts_head.") for k in res.missing_keys):
                raise RuntimeError(
                    f"Stage-1 checkpoint mismatch under use_potts=True: "
                    f"unexpected={res.unexpected_keys}, missing={res.missing_keys}"
                )
        else:
            base.load_state_dict(sd, strict=True)
        for p in base.ligandmpnn.parameters():
            p.requires_grad = False
        base.ligandmpnn.eval()
    adapter = CatalyticShellAdapter(hidden_dim=hidden_dim, n_heads=n_heads, reuse_layers=adapter_reuse_layers).to(device)
    return LigandChorusV3(base, adapter).to(device)


__all__ = [
    "ADAPTER_CTX_ATOMS",
    "CatalyticShellAdapter",
    "LigandChorusV3",
    "LigandChorusV3Base",
    "build_v3_stage1_model",
    "build_v3_stage2_model",
    "encode_stage2",
    "extract_48_ligand_context",
]
