#!/usr/bin/env python3
"""Pilot Stage-2b: Frozen Native ctx=25 Encoder + Zero-Init Shell-Gated 48-Atom Catalytic Adapter.

Directly addresses the exact root causes proved in Pilot Stage-2a (10k early-stop):
  - KEEPS official LigandMPNN encoder 100% BITWISE FROZEN at its native ctx=25
    (zero Step-0 shock, zero loo_nov erosion, zero scaffold drift, ~3x faster training!).
  - Attaches a lightweight Zero-Initialized CatalyticShellAdapter (~160k params) that:
      1) Reads up to 48 nearest ligand atoms independently of LigandMPNN's 25-atom encoder
      2) Computes physics-grounded catalytic features: d(CB/CA) RBFs, local-frame orientation,
         10-class catalytic chemistry (C/N/O/P/S/Halogen/Catalytic-Metal/Redox-Metal/Other/Covalent-prox),
         plus multi-shell ligand density/composition summary
      3) Pools via 2-head residue-to-48-atom attention STRICTLY on shell residues (shell == True)
      4) Injects via zero-initialized channel gate -> Step 0 is 100% bitwise identical to V2.3-200k!
  - Uses balanced 70% Enzyme V3 / 30% Clean Plan A anti-forgetting replay:
      - Phase 2A (steps 1..10,000): All Enzyme V3 (mild 1.5x rare-modality & EC1 emphasis) + 30% Plan A
      - Phase 2B (steps 10,001..15,000): Pure Tier-1 crystal enzymes (zero jitter) + 30% Plan A
  - Evaluates at 0/5k/10k/15k on val_v3 and at completion on EnzBench-Dev (3+1 and 8+2 warm).
    Strictly NEVER touches sealed EnzBench-Blind!
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO_V23), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train import compute_v2_loss
from reproduction.v2_enzyme.train_v23 import MmapPool, vectorized_feature_dict

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
GEN_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")
ENZ_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")

OUT_DIR = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/pilot_stage2b_shell_adapter")
ADAPTER_CTX_ATOMS = 48

# Periodic-table atomic number -> catalytic chemical group (0..8)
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu2_temp_c() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "2", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def thermal_guard(hi: int = 78, lo: int = 68):
    t = gpu2_temp_c()
    if t >= hi:
        print(f"[THERMAL] GPU 2 at {t}C >= {hi}C, pausing until <= {lo}C...", flush=True)
        while gpu2_temp_c() > lo:
            time.sleep(15)
        print(f"[THERMAL] Resumed at {gpu2_temp_c()}C", flush=True)


def extract_48_ligand_context(X_backbone: torch.Tensor, Y_global: torch.Tensor, Y_t_global: torch.Tensor):
    """Extract nearest 48 global ligand atoms per residue [1, L, 48, 3], [1, L, 48], [1, L, 48]."""
    device = X_backbone.device
    L = X_backbone.shape[1]
    Y48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, 3, device=device, dtype=torch.float32)
    Yt48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, device=device, dtype=torch.long)
    Ym48 = torch.zeros(1, L, ADAPTER_CTX_ATOMS, device=device, dtype=torch.float32)
    if Y_global.shape[0] > 0:
        Ca = X_backbone[0, :, 1, :]  # [L, 3]
        d = torch.cdist(Ca, Y_global)  # [L, A]
        k = min(ADAPTER_CTX_ATOMS, Y_global.shape[0])
        _, idx = torch.topk(d, k, dim=1, largest=False)
        Y48[0, :, :k] = Y_global[idx]
        Yt48[0, :, :k] = Y_t_global[idx]
        Ym48[0, :, :k] = 1.0
    return Y48, Yt48, Ym48


class CatalyticShellAdapter(nn.Module):
    """Zero-initialized, shell-gated 48-atom chemical & multi-ligand attention adapter."""

    def __init__(self, hidden_dim: int = 128, n_heads: int = 4):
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
        # Global pocket chemical summary dim: 12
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
        # ZERO-INITIALIZED gate -> Step 0 is 100% bitwise identical to base model!
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def forward(self, h_V: torch.Tensor, X: torch.Tensor, Y48: torch.Tensor, Yt48: torch.Tensor, Ym48: torch.Tensor, shell: torch.Tensor):
        """Compute residual update strictly on shell residues [B, L, D]."""
        shell_idx = shell[0].nonzero(as_tuple=False).flatten()  # [Ns]
        if shell_idx.numel() == 0:
            return h_V

        # Slice ONLY active-site shell residues (huge speedup + 0 touch on non-pocket scaffold!)
        N = X[:, shell_idx, 0, :]    # [1, Ns, 3]
        CA = X[:, shell_idx, 1, :]
        C = X[:, shell_idx, 2, :]
        Ys = Y48[:, shell_idx]       # [1, Ns, 48, 3]
        Yts = Yt48[:, shell_idx]     # [1, Ns, 48]
        Yms = Ym48[:, shell_idx]     # [1, Ns, 48]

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

        diff_ca = Ys - CA.unsqueeze(2)  # [1, Ns, 48, 3]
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
        h_a = self.atom_proj(atom_feat)  # [1, Ns, 48, D]

        # Multi-head residue-to-48-atom cross-attention
        Ns, M = h_a.shape[1], h_a.shape[2]
        h_vs = h_V[:, shell_idx]  # [1, Ns, D]
        q = self.q_proj(h_vs).view(1, Ns, self.n_heads, 1, self.head_dim)
        k = self.k_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)  # [1, Ns, H, M, hd]
        v = self.v_proj(h_a).view(1, Ns, M, self.n_heads, self.head_dim).transpose(2, 3)
        attn_logits = (q * k).sum(dim=-1) / math.sqrt(self.head_dim)  # [1, Ns, H, M]
        attn_logits = attn_logits.masked_fill(Yms[:, :, None, :] < 0.5, -1e9)
        attn_w = attn_logits.softmax(dim=-1) * (Yms[:, :, None, :] > 0.5).float()
        pooled = (attn_w.unsqueeze(-1) * v).sum(dim=3).reshape(1, Ns, self.hidden_dim)

        # Global 48-atom chemical/multi-shell summary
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
        # Multi-ligand spread: std of valid ligand coordinates around residue (distinguishes big/multi-cofactor pockets!)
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
        gated = self.gate * delta  # [1, Ns, D]

        out = h_V.clone()
        out[:, shell_idx] = out[:, shell_idx] + gated
        return out


def fetch_pool_with_48(pool: MmapPool, idx: int, device, *, jitter_sigma: float = 0.0, generator=None):
    raw_i = pool.indices[idx]
    m = pool.meta[idx]
    r0, a0 = int(pool.offsets[raw_i, 0]), int(pool.offsets[raw_i, 1])
    r1, a1 = int(pool.offsets[raw_i + 1, 0]), int(pool.offsets[raw_i + 1, 1])

    X = torch.from_numpy(np.array(pool.X[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
    S = torch.from_numpy(np.array(pool.S[r0:r1], copy=True)).to(device=device, dtype=torch.long)
    rm = torch.from_numpy(np.array(pool.rm[r0:r1], copy=True)).to(device=device, dtype=torch.float32)
    cl = torch.from_numpy(np.array(pool.cl[r0:r1], copy=True)).to(device=device, dtype=torch.long)
    lm = torch.from_numpy(np.array(pool.lm[r0:r1], copy=True)).to(device=device, dtype=torch.bool).unsqueeze(0)
    Y = torch.from_numpy(np.array(pool.Y[a0:a1], copy=True)).to(device=device, dtype=torch.float32)
    Yt = torch.from_numpy(np.array(pool.Yt[a0:a1], copy=True)).to(device=device, dtype=torch.long)

    if jitter_sigma > 0.0 and m.get("tier", 0) == 2 and Y.shape[0] > 0:
        noise = torch.randn(Y.shape, device=device, dtype=torch.float32, generator=generator)
        Y = Y + jitter_sigma * noise

    # Native ctx=25 feature_dict for frozen LigandMPNN encoder!
    if Y.shape[0] > 0:
        feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=25)
    else:
        feat = vectorized_feature_dict(
            X, S,
            torch.zeros(1, 3, device=device), torch.zeros(1, device=device, dtype=torch.long),
            rm, cl, num_ligand_atoms=25,
        )
        feat["Y_m"].zero_()

    # Independent 48-atom context for CatalyticShellAdapter
    Y48, Yt48, Ym48 = extract_48_ligand_context(feat["X"], Y, Yt)
    return feat, (Y48, Yt48, Ym48), lm, m


def encode_with_adapter(model, adapter, feat, ctx48):
    """Frozen native ctx=25 encoder + trainable vcb_mlp + zero-init shell-gated 48-atom adapter."""
    with torch.no_grad():
        static_enc = model.encode_static(feat)
    h_V, h_E, E_idx, vcb_emb, shell = model.apply_vcb(static_enc)
    Y48, Yt48, Ym48 = ctx48
    h_V = adapter(h_V, feat["X"], Y48, Yt48, Ym48, shell)
    return h_V, h_E, E_idx, vcb_emb, shell


def load_val_v3_cases(smoke: bool = False):
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        in_r = [r for r in rows if r.get("val_subset") == "val_v3_in_family"][:3]
        nv_r = [r for r in rows if r.get("val_subset") == "val_v3_novel_fam"][:3]
        rows = in_r + nv_r
    cases = []
    for r in rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, "cpu", num_ligand_atoms=25)
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)

        native = feat["S"]
        tcl = r["target_chain_labels"]
        score_mask = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long))
        score_mask = score_mask & (native >= 0) & (native < 20)
        pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(score_mask[0, int(p)])]
        cases.append({
            "key": r["key"],
            "subset": r["val_subset"],
            "modality": r.get("modality", "unknown"),
            "feat": feat,
            "ctx48": ctx48,
            "score_mask": score_mask[0],
            "pocket_p": torch.tensor(pos, dtype=torch.long),
        })
    return cases


@torch.inference_mode()
def evaluate_val_v3(model, adapter, val_cases, *, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0):
    model.eval()
    adapter.eval()
    pairs = torch.triu_indices(10, 10, offset=1, device=DEVICE)
    per_struct = []
    loo_all, loo_nov = [], []
    for idx, c in enumerate(val_cases):
        f = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in c["feat"].items()}
        ctx48 = tuple(t.to(DEVICE) for t in c["ctx48"])
        enc = encode_with_adapter(model, adapter, f, ctx48)
        mask = f["mask"]
        design = mask.bool() & f["chain_mask"].bool()
        pred = model.sample_v2(
            enc, mask, design, samples=10,
            inside=inside, outside=outside, rounds=rounds, refine_rounds=refine,
            remask_frac=0.20, shell_bonus=sb, seed=idx,
        )
        chain_m = c["score_mask"].to(DEVICE)
        pocket_p = c["pocket_p"].to(DEVICE)
        m = val_metrics(pred, f["S"], chain_m, pocket_p, pairs)
        per_struct.append({**m, "subset": c["subset"], "modality": c["modality"]})

        P = int(pocket_p.numel())
        native = f["S"]
        h_V, h_E, E_idx, vcb_emb, shell = enc
        t_val = max(int(chain_m.sum().item()) - 1, 0) / max(int(chain_m.sum().item()), 1)
        preds_chunks = []
        for s0 in range(0, P, 16):
            s1 = min(P, s0 + 16)
            k = s1 - s0
            sub_p = pocket_p[s0:s1]
            seq_loo = native.expand(k, -1).clone()
            seq_loo[:, ~chain_m.bool()] = model.mask_token
            seq_loo[torch.arange(k, device=DEVICE), sub_p] = model.mask_token
            enc_loo = (
                h_V.expand(k, *h_V.shape[1:]),
                h_E.expand(k, *h_E.shape[1:]),
                E_idx.expand(k, *E_idx.shape[1:]),
                vcb_emb.expand(k, *vcb_emb.shape[1:]) if vcb_emb is not None else None,
                shell.expand(k, *shell.shape[1:]),
            )
            t_loo = torch.full((k,), t_val, device=DEVICE)
            logits_loo = model.decode(enc_loo, mask.expand(k, -1), seq_loo, t_loo)
            preds_chunks.append(logits_loo[torch.arange(k, device=DEVICE), sub_p].argmax(-1))
        loo_sc = float((torch.cat(preds_chunks, dim=0) == native[0, pocket_p]).float().mean().item())
        loo_all.append(loo_sc)
        if c["subset"] == "val_v3_novel_fam":
            loo_nov.append(loo_sc)

    def agg(rs):
        if not rs:
            return {}
        ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
        return {
            "n": len(rs),
            "mean": {k: round(mean(x[k] for x in rs), 5) for k in ks},
            "median": {k: round(median(x[k] for x in rs), 5) for k in ks},
        }

    in_rs = [x for x in per_struct if x["subset"] == "val_v3_in_family"]
    nov_rs = [x for x in per_struct if x["subset"] == "val_v3_novel_fam"]
    by_mod = defaultdict(list)
    for x in per_struct:
        by_mod[x["modality"]].append(x)

    return {
        "overall": agg(per_struct),
        "in_family": agg(in_rs),
        "novel_fam": agg(nov_rs),
        "oracle_loo_mean": round(mean(loo_all), 5),
        "oracle_loo_novel_mean": round(mean(loo_nov), 5) if loo_nov else 0.0,
        "gate_abs_mean": round(float(adapter.gate.detach().abs().mean().item()), 5),
        "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
    }


@torch.inference_mode()
def evaluate_enzbench_dev(model, adapter, *, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0):
    model.eval()
    adapter.eval()
    panel = [json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in (json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    pairs = np.triu_indices(10, k=1)

    enz_rows, nonenz_rows = [], []
    for idx, row in enumerate(panel):
        key = row["key"]
        ref = refs[key]
        rec = load_record(Path(row["e18_input_path"]))
        mapping = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=25)
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=DEVICE)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=DEVICE)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)

        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()
        enc = encode_with_adapter(model, adapter, feat, ctx48)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tok = model.sample_v2(
            enc, feat["mask"], design, samples=10,
            inside=inside, outside=outside, rounds=rounds, refine_rounds=refine,
            remask_frac=0.20, shell_bonus=sb, seed=SEED_BASE + idx,
        )
        sub = tok[:, ch_idx].cpu().numpy()
        seqs = ["".join(AA[int(c)] if int(c) < 20 else "X" for c in s) for s in sub]
        sc = score_panel({key: ref}, {"m": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["m"]
        sc["chain_diversity"] = float((sub[pairs[0]] != sub[pairs[1]]).mean())
        rec_s = {**sc, "group": row["group"], "is_post_lmpnn": bool(row.get("is_post_lmpnn")), "family_id": row["family_id"], "modality": row["modality"], "ec1": str(row["ec1"])}
        if row["group"] == "enzyme_dev":
            enz_rows.append(rec_s)
        else:
            nonenz_rows.append(rec_s)

    def agg(rs):
        ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
        return {
            "n": len(rs),
            "median": {k: round(median(x[k] for x in rs), 5) for k in ks},
            "mean": {k: round(mean(x[k] for x in rs), 5) for k in ks},
        }

    post12 = [r for r in enz_rows if r["is_post_lmpnn"]]
    by_mod, by_ec = defaultdict(list), defaultdict(list)
    for r in enz_rows:
        by_mod[r["modality"]].append(r)
        by_ec[r["ec1"]].append(r)
    by_fam = defaultdict(list)
    for r in nonenz_rows:
        by_fam[r["family_id"]].append(r["pocket_recovery"])
    nonenz_macro = round(mean(median(v) for v in by_fam.values()), 5)

    return {
        "enzyme_dev_all81": agg(enz_rows),
        "enzyme_dev_post_lmpnn_12": agg(post12),
        "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
        "by_ec1": {k: agg(v) for k, v in sorted(by_ec.items())},
        "nonenzyme_60": {**agg(nonenz_rows), "pocket_macro_7fam_med": nonenz_macro},
    }


class WeightedDeck:
    def __init__(self, indices: list[int], weights: list[float], seed: int):
        self.indices = indices
        self.weights = np.asarray(weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        self.rng = np.random.default_rng(seed)
        self.buf = []

    def next(self) -> int:
        if not self.buf:
            self.buf = self.rng.choice(self.indices, size=4096, replace=True, p=self.weights).tolist()
        return int(self.buf.pop())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--phase2a-steps", type=int, default=10000)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-adapter", type=float, default=3e-4)
    ap.add_argument("--lr-dec", type=float, default=1.5e-5)
    ap.add_argument("--pocket-weight", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 6
        args.phase2a_steps = 4
        args.val_every = 3

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)

    t0 = time.monotonic()
    gen_pool = MmapPool(GEN_MMAP, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(ENZ_MMAP, limit=16 if args.smoke else 0)

    idx_all, w_all, idx_t1, w_t1 = [], [], [], []
    rare_mods = {"multi_ligand", "covalent", "catalytic_metal", "short_peptide"}
    for i, m in enumerate(enz_pool.meta):
        mod = str(m.get("modality") or "")
        ec1 = str(m.get("ec1") or "")
        mult = 1.0
        if mod in rare_mods:
            mult *= 1.5
        if ec1 == "1":
            mult *= 1.3
        idx_all.append(i)
        w_all.append(mult)
        if int(m.get("tier") or 0) == 1:
            idx_t1.append(i)
            w_t1.append(mult)

    deck_2a = WeightedDeck(idx_all, w_all, args.seed + 1)
    deck_2b = WeightedDeck(idx_t1, w_t1, args.seed + 2)
    deck_gen = WeightedDeck(list(range(len(gen_pool))), [1.0] * len(gen_pool), args.seed + 3)

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE)
    model.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    for p in model.ligandmpnn.parameters():
        p.requires_grad = False
    model.ligandmpnn.eval()
    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}

    adapter = CatalyticShellAdapter(hidden_dim=128, n_heads=4).to(DEVICE)
    dec_params = list(model.decoder_parameters())
    ad_params = list(adapter.parameters())

    print(
        f"Loaded pools: gen={len(gen_pool)}, enz={len(idx_all)}, T1={len(idx_t1)} | "
        f"encoder=100%_FROZEN_ctx25 | adapter_params={sum(p.numel() for p in ad_params):,} | decoder_params={sum(p.numel() for p in dec_params):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": ad_params, "lr": args.lr_adapter, "weight_decay": 0.01},
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
        ]
    )
    warmup = 2 if args.smoke else 300

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = min(max((step - warmup) / max(args.steps - warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    val_cases = load_val_v3_cases(smoke=args.smoke)

    v0 = evaluate_val_v3(model, adapter, val_cases)
    print(
        f"[Step 0 BITWISE BASE] val_v3 pkt={v0['overall']['mean']['pocket_recovery']*100:.2f}% "
        f"chn={v0['overall']['mean']['chain_recovery']*100:.2f}% | in={v0['in_family']['mean']['pocket_recovery']*100:.2f}% "
        f"nov={v0['novel_fam']['mean']['pocket_recovery']*100:.2f}% | loo={v0['oracle_loo_mean']*100:.2f}% "
        f"loo_nov={v0['oracle_loo_novel_mean']*100:.2f}% | multi={v0['by_modality'].get('multi_ligand',{}).get('mean',{}).get('pocket_recovery',0)*100:.2f}%",
        flush=True,
    )

    curve = [{"step": 0, "phase": "init_zero_gate", **v0}]
    best_nov = v0["novel_fam"]["mean"]["pocket_recovery"]
    best_nov_path = OUT_DIR / "pilot_stage2b_best_novel.pt"
    last_path = OUT_DIR / "pilot_stage2b_last.pt"

    # 70:30 enzyme:general anti-forgetting quota (14 enz, 6 gen per 20 samples)
    quota_pattern = [True] * 14 + [False] * 6
    q_ptr = 0
    loss_buf = []
    t_log = time.monotonic()

    for step in range(1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard(78, 68)
        in_phase2b = step > args.phase2a_steps
        model.train()
        model.ligandmpnn.eval()
        adapter.train()

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, ctx48, lm, meta = fetch_pool_with_48(enz_pool, idx, DEVICE, jitter_sigma=jitter, generator=gen)
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
            else:
                idx = deck_gen.next()
                feat, ctx48, lm, meta = fetch_pool_with_48(gen_pool, idx, DEVICE, jitter_sigma=0.0, generator=gen)
                sw = 1.0

            enc = encode_with_adapter(model, adapter, feat, ctx48)
            valid = feat["mask"].bool() & lm
            if not bool(valid.any()):
                valid = feat["mask"].bool()

            ce, _ = compute_v2_loss(
                model, enc, feat["mask"], feat["S"], valid,
                is_enzyme=is_enz,
                pocket_weight=args.pocket_weight,
                label_smoothing=0.0,
                remask_train=True,
                remask_prob=0.35,
                anisotropic_mask=True,
                generator=gen,
            )
            (ce * sw / args.batch_size).backward()
            step_ce += float(ce.item()) / args.batch_size

        if args.smoke and step == 1:
            ad_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in ad_params if p.grad is not None))
            assert ad_gn > 0.0, "Adapter received zero gradient!"
            print(f"[SMOKE CHECK OK] adapter_grad_norm={ad_gn:.5f} VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

        torch.nn.utils.clip_grad_norm_(ad_params + dec_params, 1.0)
        optimizer.step()
        scheduler.step()
        loss_buf.append(step_ce)

        if step == 1 or step % 1000 == 0 or step == args.phase2a_steps or step == args.steps:
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(loss_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            g_abs = float(adapter.gate.detach().abs().mean().item())
            print(
                f"[step {step:5d}/{args.steps} {phase_tag}] ce={mean(loss_buf):.4f} gate={g_abs:.4f} "
                f"lr_ad={optimizer.param_groups[0]['lr']:.2e} lr_dec={optimizer.param_groups[1]['lr']:.2e} "
                f"speed={rate:.2f} it/s T={gpu2_temp_c()}C VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )
            loss_buf.clear()
            t_log = time.monotonic()

        if step % args.val_every == 0 or step == args.steps:
            vr = evaluate_val_v3(model, adapter, val_cases)
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            curve.append({"step": step, "phase": phase_tag, **vr})
            (OUT_DIR / "val_v3_curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")

            ov_p = vr["overall"]["mean"]["pocket_recovery"]
            ov_c = vr["overall"]["mean"]["chain_recovery"]
            in_p = vr["in_family"]["mean"]["pocket_recovery"]
            nv_p = vr["novel_fam"]["mean"]["pocket_recovery"]
            ml_p = vr["by_modality"].get("multi_ligand", {}).get("mean", {}).get("pocket_recovery", 0.0)
            print(
                f"  >>> [VAL step={step:5d} {phase_tag}] pkt={ov_p*100:.2f}% chn={ov_c*100:.2f}% | "
                f"in={in_p*100:.2f}% nov={nv_p*100:.2f}% (d={((nv_p-v0['novel_fam']['mean']['pocket_recovery'])*100):+.2f}) | "
                f"loo={vr['oracle_loo_mean']*100:.2f}% loo_nov={vr['oracle_loo_novel_mean']*100:.2f}% | "
                f"multi={ml_p*100:.2f}% gate={vr['gate_abs_mean']:.4f}",
                flush=True,
            )
            if nv_p > best_nov:
                best_nov = nv_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, best_nov_path)

    # Verify encoder bitwise unchanged!
    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    assert enc_unchanged, "LigandMPNN encoder changed unexpectedly!"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, last_path)
    if not best_nov_path.is_file():
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, best_nov_path)

    if args.smoke:
        print(f"=== SMOKE TEST PASSED CLEANLY (encoder_bitwise_unchanged={enc_unchanged}) ===", flush=True)
        return

    print("\n=== Evaluating Stage-2b Shell-Adapter on EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) ===", flush=True)
    eval_report = {}
    for tag, ckpt_p in [("stage2b_last_15k", last_path), ("stage2b_best_novel", best_nov_path)]:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        adapter.load_state_dict(ck["adapter"], strict=True)
        r_3p1 = evaluate_enzbench_dev(model, adapter, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0)
        r_8p2 = evaluate_enzbench_dev(model, adapter, inside=0.31, outside=0.46, rounds=8, refine=2, sb=-0.15)
        eval_report[tag] = {"ckpt": str(ckpt_p), "sha256": sha256_file(ckpt_p), "mode_3p1": r_3p1, "mode_8p2_warm": r_8p2}
        for mtag, r in [("3+1", r_3p1), ("8+2w", r_8p2)]:
            e81 = r["enzyme_dev_all81"]
            p12 = r["enzyme_dev_post_lmpnn_12"]
            n60 = r["nonenzyme_60"]
            ml = r["by_modality"].get("multi_ligand", {}).get("mean", {}).get("pocket_recovery", 0.0)
            ec1 = r["by_ec1"].get("1", {}).get("mean", {}).get("pocket_recovery", 0.0)
            print(
                f"  {tag:18s} [{mtag:4s}] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
                f"chn={e81['mean']['chain_recovery']*100:.2f}% | post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
                f"| multi={ml*100:.2f}% EC1={ec1*100:.2f}% | nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}%",
                flush=True,
            )

    summary = {
        "config": vars(args),
        "encoder_bitwise_unchanged": enc_unchanged,
        "adapter_ctx_atoms": ADAPTER_CTX_ATOMS,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "val_v3_curve": curve,
        "enzbench_dev": eval_report,
    }
    out_json = OUT_DIR / "pilot_stage2b_full_report.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Pilot Stage-2b full report to {out_json} (elapsed {(time.monotonic()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
