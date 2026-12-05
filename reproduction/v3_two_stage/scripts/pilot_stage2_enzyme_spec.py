#!/usr/bin/env python3
"""Pilot Stage-2 (Option A): 30k-step Enzyme Specialization from locked V2.3-200k on RTX 5090 GPU 2.

Tests the 4 core Stage-2 hypotheses in ~1.2-1.5 hours before committing to full Two-Stage V3:
  1. Partial encoder unfreezing: KEEP backbone GNN (W_e + encoder_layers) 100% FROZEN;
     unfreeze ONLY top ligand-context attention (W_v, W_c, W_nodes_y, W_edges_y,
     y_context_encoder_layers, context_encoder_layers, V_C, V_C_norm) at 4x smaller lr + L2-SP anchor.
  2. Expanded ligand receptive field: num_ligand_atoms = 25 -> 48 (permutation-invariant, zero shape conflict)
     to directly address multi_ligand (FAD/NAD/HEM) & EC 1 dual-cofactor pockets.
  3. Enzyme-dominant curriculum (85% Enzyme / 15% Clean Plan A anti-forgetting replay) with
     2.0x sampling emphasis on rare catalytic modalities (multi_ligand, covalent, catalytic_metal,
     short_peptide) and EC 1 oxidoreductases.
  4. Two-phase polish:
     - Phase 2A (steps 1..20,000): All Enzyme V3 (Tier-1 + Tier-2 w=0.8 jitter=0.15A) + 15% Plan A
     - Phase 2B (steps 20,001..30,000): Pure Tier-1 crystal enzymes (12,423, zero jitter) + 15% Plan A

Evaluates every 5,000 steps on val_v3 (overall + in_family + novel_fam + 5 modalities + oracle_loo),
then evaluates best & final checkpoints on EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) under
both 3+1 (0.28/0.43) and 8+2 (sb=-0.15, 0.31/0.46). Strictly NEVER touches sealed EnzBench-Blind!
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO_V23), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.v2_model import virtual_cb_geometry
from reproduction.v2_enzyme.eval import build_from_protocol
from reproduction.v2_enzyme.train import compute_v2_loss
from reproduction.v2_enzyme.train_v23 import MmapPool

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2

V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")
GEN_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")
ENZ_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")

OUT_DIR = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/pilot_stage2_ctx48_vc")

NUM_LIGAND_ATOMS = 48
CHUNK_LEN_CTX = 256
GRAD_CKPT_LEN_CTX = 384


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


def vectorized_feature_dict_ctx(X, S, Y_global, Y_t_global, residue_mask, chain_labels, *, num_ligand_atoms=NUM_LIGAND_ATOMS):
    """Build LigandMPNN feature_dict with arbitrary num_ligand_atoms (handles 0-atom general structures cleanly)."""
    device = X.device
    L = X.shape[0]
    Y = torch.zeros(L, num_ligand_atoms, 3, device=device, dtype=torch.float32)
    Y_t = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.long)
    Y_m = torch.zeros(L, num_ligand_atoms, device=device, dtype=torch.float32)

    if Y_global.shape[0] > 0:
        Ca = X[:, 1, :]
        distances = torch.cdist(Ca, Y_global)
        num_atoms = min(num_ligand_atoms, Y_global.shape[0])
        _, nearest_indices = torch.topk(distances, num_atoms, dim=1, largest=False)
        Y[:, :num_atoms] = Y_global[nearest_indices]
        Y_t[:, :num_atoms] = Y_t_global[nearest_indices]
        Y_m[:, :num_atoms] = 1.0

    X = X.unsqueeze(0)
    S = S.unsqueeze(0)
    Y = Y.unsqueeze(0)
    Y_t = Y_t.unsqueeze(0)
    Y_m = Y_m.unsqueeze(0)
    mask = residue_mask.unsqueeze(0)
    chain_labels = chain_labels.unsqueeze(0)
    chain_mask = torch.ones_like(mask)
    R_idx = torch.arange(L, device=device).unsqueeze(0)
    bias = torch.zeros(1, L, 21, device=device, dtype=torch.float32)

    xyz_37 = torch.zeros(1, L, 37, 3, device=device, dtype=torch.float32)
    xyz_37_m = torch.zeros(1, L, 37, device=device, dtype=torch.float32)
    xyz_37[:, :, :4, :] = X
    xyz_37_m[:, :, :4] = 1.0

    Ca_b, N_b, C_b = X[:, :, 1, :], X[:, :, 0, :], X[:, :, 2, :]
    b = Ca_b - N_b
    c = C_b - Ca_b
    a = torch.cross(b, c, dim=-1)
    xyz_37[:, :, 4, :] = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + Ca_b
    xyz_37_m[:, :, 4] = 1.0

    return {
        "X": X, "S": S, "Y": Y, "Y_t": Y_t, "Y_m": Y_m,
        "mask": mask, "chain_mask": chain_mask, "R_idx": R_idx,
        "chain_labels": chain_labels, "bias": bias,
        "temperature": 0.1, "batch_size": 1,
        "symmetry_residues": [[]], "symmetry_weights": [[]],
        "xyz_37": xyz_37, "xyz_37_m": xyz_37_m,
    }


def fetch_pool_ctx(pool: MmapPool, idx: int, device, *, jitter_sigma: float = 0.0, generator=None):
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

    feat = vectorized_feature_dict_ctx(X, S, Y, Yt, rm, cl, num_ligand_atoms=NUM_LIGAND_ATOMS)
    return feat, lm, m


def setup_partial_unfreeze(model):
    """Freeze backbone GNN; unfreeze ONLY top ligand-context attention + decoder."""
    enc = model.ligandmpnn
    enc.features.atom_context_num = NUM_LIGAND_ATOMS

    for p in enc.parameters():
        p.requires_grad = False

    vc_modules = [
        enc.W_v,
        enc.W_c,
        enc.W_nodes_y,
        enc.W_edges_y,
        enc.y_context_encoder_layers,
        enc.context_encoder_layers,
        enc.V_C,
        enc.V_C_norm,
    ]
    vc_params = []
    for mod in vc_modules:
        for p in mod.parameters():
            p.requires_grad = True
            vc_params.append(p)

    # Snapshot initial official LigandMPNN ligand-context weights for L2-SP anchor
    vc_init = [p.detach().clone() for p in vc_params]
    dec_params = list(model.decoder_parameters())
    return vc_params, vc_init, dec_params


def encode_partial_unfreeze(model, feature_dict, *, train_vc: bool):
    """Run frozen backbone GNN under no_grad, then top ligand-context attention with optional gradients."""
    enc = model.ligandmpnn
    blind_f = {**feature_dict, "S": torch.full_like(feature_dict["S"], model.mask_token)}
    mask = blind_f["mask"]

    # 1. Strictly frozen feature extraction + 3-layer backbone GNN
    enc.eval()
    with torch.no_grad():
        features = enc.features(blind_f, return_geometry=enc.geometry_attention)
        V, E, E_idx, Y_nodes, Y_edges, Y_m = features[:6]
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device, dtype=E.dtype)
        h_E = enc.W_e(E)
        from ligandchorus._vendor.model_utils import gather_nodes
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in enc.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend, None)
        geom_feats, shell = virtual_cb_geometry(
            blind_f,
            cb_cutoff=model.shell_cb_cutoff,
            cos_min=model.shell_cos_min,
            ca_cutoff=model.shell_ca_cutoff,
        )

    # 2. Top ligand-context attention block (grad-enabled during training!)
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
    use_ckpt = train_vc and (L > GRAD_CKPT_LEN_CTX)
    ctx_mgr = torch.enable_grad() if train_vc else torch.no_grad()
    with ctx_mgr:
        if L > GRAD_CKPT_LEN_CTX:
            chunks = []
            for s0 in range(0, L, CHUNK_LEN_CTX):
                s1 = min(L, s0 + CHUNK_LEN_CTX)
                args_c = (
                    h_V[:, s0:s1], V[:, s0:s1],
                    Y_nodes[:, s0:s1], Y_edges[:, s0:s1], Y_m[:, s0:s1],
                    mask[:, s0:s1],
                )
                if use_ckpt:
                    chunks.append(checkpoint(_context_block, *args_c, use_reentrant=False))
                else:
                    chunks.append(_context_block(*args_c))
            h_V_C = torch.cat(chunks, dim=1)
        else:
            h_V_C = _context_block(h_V, V, Y_nodes, Y_edges, Y_m, mask)
        h_V = h_V + enc.V_C_norm(h_V_C)  # eval dropout=0 keeps clean residual

    vcb_emb = model.vcb_norm(model.vcb_mlp(geom_feats)) if model.use_vcb else None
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
        feat = structure_to_feature_dict(rec, "cpu", num_ligand_atoms=NUM_LIGAND_ATOMS)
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
            "score_mask": score_mask[0],
            "pocket_p": torch.tensor(pos, dtype=torch.long),
        })
    return cases


@torch.inference_mode()
def evaluate_val_v3(model, val_cases, *, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0):
    model.eval()
    pairs = torch.triu_indices(10, 10, offset=1, device=DEVICE)
    per_struct = []
    loo_all, loo_nov = [], []
    for idx, c in enumerate(val_cases):
        f = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in c["feat"].items()}
        enc = encode_partial_unfreeze(model, f, train_vc=False)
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

        # Oracle LOO on pocket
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
        "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
    }


@torch.inference_mode()
def evaluate_enzbench_dev(model, *, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0):
    model.eval()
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
        feat = structure_to_feature_dict(rec, DEVICE, num_ligand_atoms=NUM_LIGAND_ATOMS)
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()
        enc = encode_partial_unfreeze(model, feat, train_vc=False)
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
    """Deterministic weighted index sampler with epoch reshuffling."""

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
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--phase2a-steps", type=int, default=20000)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-dec", type=float, default=6e-5)
    ap.add_argument("--lr-vc", type=float, default=1.5e-5)
    ap.add_argument("--l2sp", type=float, default=1e-3)
    ap.add_argument("--pocket-weight", type=float, default=1.8)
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

    # Build Phase 2A (all V3, upweighting rare catalytic modalities & EC 1) and Phase 2B (pure Tier-1 crystal) decks
    idx_all, w_all = [], []
    idx_t1, w_t1 = [], []
    rare_mods = {"multi_ligand", "covalent", "catalytic_metal", "short_peptide"}
    for i, m in enumerate(enz_pool.meta):
        mod = str(m.get("modality") or "")
        ec1 = str(m.get("ec1") or "")
        mult = 1.0
        if mod in rare_mods:
            mult *= 2.0
        if ec1 == "1":
            mult *= 1.5
        idx_all.append(i)
        w_all.append(mult)
        if int(m.get("tier") or 0) == 1:
            idx_t1.append(i)
            w_t1.append(mult)

    deck_2a = WeightedDeck(idx_all, w_all, args.seed + 1)
    deck_2b = WeightedDeck(idx_t1, w_t1, args.seed + 2)
    deck_gen = WeightedDeck(list(range(len(gen_pool))), [1.0] * len(gen_pool), args.seed + 3)

    print(
        f"Pools loaded: general={len(gen_pool)}, enz_all={len(idx_all)}, enz_tier1={len(idx_t1)} | "
        f"ctx_atoms={NUM_LIGAND_ATOMS}, steps={args.steps} (2A={args.phase2a_steps}, 2B={args.steps-args.phase2a_steps})",
        flush=True,
    )

    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    model = build_from_protocol(proto).to(DEVICE)
    model.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    vc_params, vc_init, dec_params = setup_partial_unfreeze(model)

    n_vc = sum(p.numel() for p in vc_params)
    n_dec = sum(p.numel() for p in dec_params)
    n_frozen_bb = sum(p.numel() for p in model.ligandmpnn.encoder_layers.parameters()) + sum(p.numel() for p in model.ligandmpnn.W_e.parameters())
    print(f"Params: frozen_backbone_gnn={n_frozen_bb:,} | unfrozen_ligand_vc={n_vc:,} | trainable_decoder={n_dec:,}", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
            {"params": vc_params, "lr": args.lr_vc, "weight_decay": 0.0},  # L2-SP handles anchor regularization!
        ]
    )
    warmup = 2 if args.smoke else 500

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(warmup, 1))
        prog = min(max((step - warmup) / max(args.steps - warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    val_cases = load_val_v3_cases(smoke=args.smoke)

    # Step 0 baseline check with ctx=48 BEFORE any gradient updates
    v0 = evaluate_val_v3(model, val_cases)
    print(
        f"[Step 0 ctx=48 zero-shot] val_v3 pkt={v0['overall']['mean']['pocket_recovery']*100:.2f}% "
        f"chn={v0['overall']['mean']['chain_recovery']*100:.2f}% | in={v0['in_family']['mean']['pocket_recovery']*100:.2f}% "
        f"nov={v0['novel_fam']['mean']['pocket_recovery']*100:.2f}% | loo={v0['oracle_loo_mean']*100:.2f}% "
        f"loo_nov={v0['oracle_loo_novel_mean']*100:.2f}% | multi={v0['by_modality'].get('multi_ligand',{}).get('mean',{}).get('pocket_recovery',0)*100:.2f}%",
        flush=True,
    )

    curve = [{"step": 0, "phase": "init_ctx48", **v0}]
    best_nov = v0["novel_fam"]["mean"]["pocket_recovery"]
    best_all = v0["overall"]["mean"]["pocket_recovery"]
    best_nov_path = OUT_DIR / "pilot_stage2_best_novel.pt"
    best_all_path = OUT_DIR / "pilot_stage2_best_overall.pt"
    last_path = OUT_DIR / "pilot_stage2_last.pt"

    # 85:15 enzyme:general quota pattern (17 enzyme, 3 general per 20 samples)
    quota_pattern = [True] * 17 + [False] * 3
    q_ptr = 0

    loss_buf = []
    l2sp_buf = []
    t_log = time.monotonic()

    for step in range(1, args.steps + 1):
        if step % 200 == 1:
            thermal_guard(78, 68)
        in_phase2b = step > args.phase2a_steps
        model.train()
        model.ligandmpnn.eval()  # keep frozen backbone & deterministic dropout=0 in ligandmpnn

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, lm, meta = fetch_pool_ctx(enz_pool, idx, DEVICE, jitter_sigma=jitter, generator=gen)
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
            else:
                idx = deck_gen.next()
                feat, lm, meta = fetch_pool_ctx(gen_pool, idx, DEVICE, jitter_sigma=0.0, generator=gen)
                sw = 1.0

            enc = encode_partial_unfreeze(model, feat, train_vc=True)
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

        # L2-SP anchor penalty on unfrozen top ligand-attention weights
        if args.l2sp > 0.0:
            l2sp_loss = sum((p - p0).pow(2).sum() for p, p0 in zip(vc_params, vc_init)) * args.l2sp
            l2sp_loss.backward()
            l2sp_val = float(l2sp_loss.item())
        else:
            l2sp_val = 0.0

        # Smoke verification: backbone encoder_layers must have ZERO gradients!
        if args.smoke and step == 1:
            bb_grads = [p.grad for p in model.ligandmpnn.encoder_layers.parameters() if p.grad is not None]
            vc_grad_norm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in vc_params if p.grad is not None))
            assert len(bb_grads) == 0, "Backbone encoder_layers received gradients!"
            assert vc_grad_norm > 0.0, "Unfrozen ligand V_C received zero gradients!"
            print(f"[SMOKE CHECK OK] backbone_grads=0, vc_grad_norm={vc_grad_norm:.5f}, VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

        torch.nn.utils.clip_grad_norm_(dec_params + vc_params, 1.0)
        optimizer.step()
        scheduler.step()
        loss_buf.append(step_ce)
        l2sp_buf.append(l2sp_val)

        if step == 1 or step % 1000 == 0 or step == args.phase2a_steps or step == args.steps:
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(loss_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            print(
                f"[step {step:5d}/{args.steps} {phase_tag}] ce={mean(loss_buf):.4f} l2sp={mean(l2sp_buf):.5f} "
                f"lr_dec={optimizer.param_groups[0]['lr']:.2e} lr_vc={optimizer.param_groups[1]['lr']:.2e} "
                f"speed={rate:.2f} it/s T={gpu2_temp_c()}C VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB",
                flush=True,
            )
            loss_buf.clear()
            l2sp_buf.clear()
            t_log = time.monotonic()

        if step % args.val_every == 0 or step == args.steps:
            vr = evaluate_val_v3(model, val_cases)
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
                f"loo={vr['oracle_loo_mean']*100:.2f}% loo_nov={vr['oracle_loo_novel_mean']*100:.2f}% | multi={ml_p*100:.2f}%",
                flush=True,
            )
            if nv_p > best_nov:
                best_nov = nv_p
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_nov_path)
            if ov_p > best_all:
                best_all = ov_p
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_all_path)

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, last_path)
    if not best_nov_path.is_file():
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_nov_path)

    if args.smoke:
        print("=== SMOKE TEST PASSED CLEANLY ===", flush=True)
        return

    # Final EnzBench-Dev evaluation on last & best_novel (both 3+1 and 8+2 warm!)
    print("\n=== Evaluating Pilot Stage-2 on EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) ===", flush=True)
    eval_report = {}
    for tag, ckpt_p in [("pilot_last_30k", last_path), ("pilot_best_novel", best_nov_path)]:
        model.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True), strict=True)
        model.eval()
        r_3p1 = evaluate_enzbench_dev(model, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0)
        r_8p2 = evaluate_enzbench_dev(model, inside=0.31, outside=0.46, rounds=8, refine=2, sb=-0.15)
        eval_report[tag] = {"ckpt": str(ckpt_p), "sha256": sha256_file(ckpt_p), "mode_3p1": r_3p1, "mode_8p2_warm": r_8p2}
        for mtag, r in [("3+1", r_3p1), ("8+2w", r_8p2)]:
            e81 = r["enzyme_dev_all81"]
            p12 = r["enzyme_dev_post_lmpnn_12"]
            n60 = r["nonenzyme_60"]
            ml = r["by_modality"].get("multi_ligand", {}).get("mean", {}).get("pocket_recovery", 0.0)
            ec1 = r["by_ec1"].get("1", {}).get("mean", {}).get("pocket_recovery", 0.0)
            print(
                f"  {tag:16s} [{mtag:4s}] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
                f"chn={e81['mean']['chain_recovery']*100:.2f}% | post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
                f"| multi={ml*100:.2f}% EC1={ec1*100:.2f}% | nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}%",
                flush=True,
            )

    summary = {
        "config": vars(args),
        "num_ligand_atoms": NUM_LIGAND_ATOMS,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "val_v3_curve": curve,
        "enzbench_dev": eval_report,
    }
    out_json = OUT_DIR / "pilot_stage2_full_report.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Pilot Stage-2 full report to {out_json} (elapsed {(time.monotonic()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
