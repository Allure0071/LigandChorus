#!/usr/bin/env python3
"""Formal V3-Potts Stage-2 Enzyme Training on V4 quota_v1 (Caliby-v5 GraphPotts + Scheme E).

Unified single-run architecture validating Schemes A, D, and E on identical weights:
  - Frozen official LigandMPNN encoder (128d, ctx=25): 100% BITWISE FROZEN.
  - Stage-1 192d x 6L parallel decoder + 5 gated EdgeUpdate layers: initialized from locked
    `stage1_last.pt` (`lr_dec=4e-5`), with non-pocket forward KL anchor (`kl_weight=0.25`).
  - Zero-init shell-gated 48-atom `CatalyticShellAdapter` (`lr_adapter=2e-4`).
  - Dynamic-edge factored `GraphPottsHead` (`k_potts=24, num_factors=20, lr_potts=3e-4`),
    supervised by Pairwise Composite Pseudo-Log-Likelihood on edges touching masked residues.
  - Data: V4 `train_enzyme_v4_pre202508_quota_v1` (38,299 strict-quota enzymes + 20% catalytic
    core pinning via byte-aligned `catalytic_mask.bin`) + 25% Clean Plan A (48,485).
  - Never touches sealed `EnzBench-Blind`; post-training auto-eval reports `Dev-81`,
    `Rare-12`, and merged `General-93` separately for Modes A, D, and E.
"""

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from ligandchorus.data import (
    MmapPool,
    extract_48_ligand_context,
    load_record,
    structure_to_feature_dict,
    vectorized_feature_dict,
)
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import (
    build_v3_stage2_model,
    encode_stage2,
    potts_composite_loss,
    sha256_file,
    verify_encoder_frozen,
)

AA = "ACDEFGHIKLMNPQRSTVWY"
ENCODER_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
EXPECTED_ENC_SHA = "161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970"
STAGE1_CKPT = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L/stage1_last.pt")
EXPECTED_STAGE1_SHA = "363f26b7bda9adf72fcb68ddabfdeb1230cd03a37c23d9933adceaa9c389ab74"

ENZ_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v4_pre202508_quota_v1")
GEN_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
GENERAL93_PANEL = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl")
GENERAL93_REFS = Path("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_references.jsonl")


class WeightedDeck:
    def __init__(self, indices: list[int], weights: list[float], seed: int):
        self.indices = indices
        self.weights = np.asarray(weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        self.rng = np.random.default_rng(seed)
        self.buf: list[int] = []

    def next(self) -> int:
        if not self.buf:
            self.buf = self.rng.choice(self.indices, size=4096, replace=True, p=self.weights).tolist()
        return int(self.buf.pop())


def read_rss_gb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def gpu_temp_c(gpu_id: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def thermal_guard(gpu_id: int, high_c: int = 78, resume_c: int = 68) -> None:
    t = gpu_temp_c(gpu_id)
    if t >= high_c:
        print(f"[THERMAL GUARD] GPU {gpu_id} hit {t}C >= {high_c}C, pausing until <= {resume_c}C...", flush=True)
        while t >= resume_c:
            time.sleep(15)
            t = gpu_temp_c(gpu_id)
        print(f"[THERMAL GUARD] Resumed at {t}C.", flush=True)


def fetch_pool_item_48(
    pool: MmapPool,
    idx: int,
    device: torch.device,
    *,
    jitter_sigma: float = 0.0,
    generator: torch.Generator | None = None,
    cat_mask_mem: np.memmap | None = None,
):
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

    if jitter_sigma > 0.0 and int(m.get("tier") or 0) == 2 and Y.shape[0] > 0:
        Y = Y + jitter_sigma * torch.randn(Y.shape, device=device, dtype=torch.float32, generator=generator)

    feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=25)
    ctx48 = extract_48_ligand_context(feat["X"], Y, Yt)
    mask = feat["mask"]
    native = feat["S"]
    valid = mask.bool() & lm & (native >= 0) & (native < 20)
    if not bool(valid.any()):
        valid = mask.bool() & (native >= 0) & (native < 20)

    if cat_mask_mem is not None:
        cat_pin = (torch.from_numpy(np.array(cat_mask_mem[r0:r1], copy=True)).to(device=device) > 0).unsqueeze(0) & valid
    else:
        cat_pin = torch.zeros_like(valid)
    return feat, ctx48, mask, native, valid, cat_pin, m


def compute_stage2_potts_loss(
    model,
    ref_model,
    static_enc,
    encoded,
    mask,
    native,
    valid,
    cat_pin,
    *,
    device: torch.device,
    is_enzyme: bool,
    pocket_weight: float,
    kl_weight: float,
    potts_weight: float,
    cat_pin_prob: float,
    remask_prob: float,
    label_smoothing: float,
    generator: torch.Generator,
):
    """Joint unary CE + non-pocket KL anchor + Caliby-v5 Potts composite pseudo-likelihood."""
    shell = encoded[4]
    pw = pocket_weight if is_enzyme else 1.0
    do_remask = float(torch.rand((), device=device, generator=generator).item()) < remask_prob

    if not do_remask:
        u_t = float(torch.rand((), device=device, generator=generator).item())
        if u_t < 0.25:
            keep = torch.zeros_like(valid)
        elif u_t < 0.50:
            t_base = float(torch.rand((), device=device, generator=generator).item())
            p_keep = torch.full_like(mask, t_base)
            keep = valid & (torch.rand(native.shape, device=device, generator=generator) < p_keep)
        else:
            t_base = 0.30 + 0.65 * float(torch.rand((), device=device, generator=generator).item())
            if bool((shell & valid).any()) and float(torch.rand((), device=device, generator=generator).item()) < 0.5:
                p_out = min(max(t_base + 0.15, 0.0), 1.0)
                p_shell = min(max(t_base - 0.15, 0.0), 1.0)
                p_keep = torch.where(shell, torch.full_like(mask, p_shell), torch.full_like(mask, p_out))
            else:
                p_keep = torch.full_like(mask, t_base)
            keep = valid & (torch.rand(native.shape, device=device, generator=generator) < p_keep)

        if bool(cat_pin.any()) and float(torch.rand((), device=device, generator=generator).item()) < cat_pin_prob:
            keep = keep | cat_pin

        masked = valid & ~keep
        if not bool(masked.any()):
            masked = valid & (valid.long().cumsum(dim=1) == 1)
            keep = valid & ~masked

        noisy = native.masked_fill(~keep, model.mask_token)
        clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
        logits, potts_aux = model.decode(encoded, mask, noisy, clock, return_potts=True)
        logits = logits.float()

        ce_tok = F.cross_entropy(logits[masked], native[masked], reduction="none")
        tok_w = torch.where(shell[masked], pw, 1.0)
        ce_loss = (ce_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-6)

        potts_loss = torch.zeros((), device=device)
        if potts_weight > 0.0:
            potts_loss = potts_composite_loss(
                native,
                potts_aux,
                masked,
                shell=shell if is_enzyme else None,
                pocket_weight=pw,
                label_smoothing=label_smoothing,
            )

        kl_loss = torch.zeros((), device=device)
        non_shell_m = masked & ~shell
        if kl_weight > 0.0 and bool(non_shell_m.any()):
            with torch.no_grad():
                ref_enc = ref_model.apply_vcb(static_enc)
                ref_logits = ref_model.decode(ref_enc, mask, noisy, clock).float()
                ref_probs = ref_logits[non_shell_m].softmax(dim=-1)
            kl_loss = F.kl_div(F.log_softmax(logits[non_shell_m], dim=-1), ref_probs, reduction="batchmean")

        total = ce_loss + kl_weight * kl_loss + potts_weight * potts_loss
        return total, float(ce_loss.item()), float(potts_loss.item()), float(kl_loss.item())

    # Self-conditioned remask polish branch (supervised at W_out; Potts is supervised only on native contexts).
    t0 = 0.35 + 0.55 * float(torch.rand((), device=device, generator=generator).item())
    keep0 = valid & (torch.rand(native.shape, device=device, generator=generator) < t0)
    if bool(cat_pin.any()) and float(torch.rand((), device=device, generator=generator).item()) < cat_pin_prob:
        keep0 = keep0 | cat_pin
    masked0 = valid & ~keep0
    if not bool(masked0.any()):
        masked0 = valid & (valid.long().cumsum(dim=1) == 1)
        keep0 = valid & ~masked0
    noisy0 = native.masked_fill(~keep0, model.mask_token)
    clock0 = keep0.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        enc_det = tuple(
            x.detach() if torch.is_tensor(x)
            else ({k: v.detach() for k, v in x.items()} if isinstance(x, dict) else x)
            for x in encoded
        )
        logits0 = model.decode(enc_det, mask, noisy0, clock0).float()
        probs0 = logits0.softmax(dim=-1)
        sampled0 = torch.multinomial((logits0 / 0.28).softmax(dim=-1)[masked0], 1, generator=generator).flatten()
        cand = noisy0.clone()
        cand[masked0] = sampled0

        chosen_p = probs0.gather(-1, cand.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        n_valid = int(valid.sum().item())
        k_remask = max(1, min(n_valid, int(round(n_valid * (0.12 + 0.25 * float(torch.rand((), device=device, generator=generator).item()))))))
        ranks = chosen_p.masked_fill(~valid, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
        to_remask = valid & (ranks < k_remask)
        noisy1 = cand.masked_fill(to_remask | ~valid, model.mask_token)
        clock1 = (valid & ~to_remask).sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    logits1 = model.decode(encoded, mask, noisy1, clock1).float()
    ce_all = F.cross_entropy(logits1[valid], native[valid], reduction="none")
    bw = torch.where(to_remask[valid], 1.0, 0.3) * torch.where(shell[valid], pw, 1.0)
    ce_loss = (ce_all * bw).sum() / bw.sum().clamp_min(1e-6)

    kl_loss = torch.zeros((), device=device)
    non_shell_m = to_remask & ~shell
    if kl_weight > 0.0 and bool(non_shell_m.any()):
        with torch.no_grad():
            ref_enc = ref_model.apply_vcb(static_enc)
            ref_logits = ref_model.decode(ref_enc, mask, noisy1, clock1).float()
            ref_probs = ref_logits[non_shell_m].softmax(dim=-1)
        kl_loss = F.kl_div(F.log_softmax(logits1[non_shell_m], dim=-1), ref_probs, reduction="batchmean")

    return ce_loss + kl_weight * kl_loss, float(ce_loss.item()), 0.0, float(kl_loss.item())


@torch.inference_mode()
def load_val_v3_precomp(model, device: torch.device, *, smoke: bool = False):
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        rows = [r for r in rows if r.get("val_subset") == "val_v3_in_family"][:2] + [
            r for r in rows if r.get("val_subset") == "val_v3_novel_fam"
        ][:2]
    precomp = []
    for r in rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25)
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32, device=device)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long, device=device)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32, device=device) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
        st = model.encode_static(feat)

        native = feat["S"]
        tcl = torch.tensor(r["target_chain_labels"], dtype=torch.long, device=device)
        sm = feat["mask"].bool() & torch.isin(feat["chain_labels"], tcl) & (native >= 0) & (native < 20)
        chain_idx = torch.nonzero(sm[0], as_tuple=False).flatten()
        g2l = {int(gp): li for li, gp in enumerate(chain_idx.tolist())}
        local_pocket = [g2l[int(p)] for p in r["pocket_positions_global"] if int(p) in g2l]
        precomp.append({
            "key": r["key"],
            "subset": r["val_subset"],
            "modality": r.get("modality", "unknown"),
            "st": tuple(x.detach().cpu() for x in st),
            "X": feat["X"].cpu(),
            "ctx48": tuple(x.cpu() for x in ctx48),
            "mask": feat["mask"].cpu(),
            "design": (feat["mask"].bool() & feat["chain_mask"].bool()).cpu(),
            "native": native.cpu(),
            "chain_idx": chain_idx.cpu(),
            "local_pocket": local_pocket,
        })
    return precomp


@torch.inference_mode()
def evaluate_val_v3_modes(model, precomp, device: torch.device, *, samples: int = 4):
    """Compare Modes A (Unary 3+1), D (Potts 1-shot), and E (Potts-in-Loop 3+1) on identical weights."""
    model.eval()
    mode_specs = [
        ("mode_a_unary_3p1", dict(kind="sample_v2", use_potts=False, inside=0.28, outside=0.38, rounds=3, refine_rounds=1)),
        ("mode_e_potts_loop_3p1", dict(kind="sample_v2", use_potts=True, potts_sweeps=20, potts_temp_init=0.38, inside=0.28, outside=0.38, rounds=3, refine_rounds=1)),
        ("mode_d_potts_1shot", dict(kind="potts_1shot", inside=0.10, outside=0.15, num_sweeps=100)),
    ]
    rows_by_mode = {m: [] for m, _ in mode_specs}
    ms_by_mode = {m: [] for m, _ in mode_specs}
    nll_all, nll_nov = [], []

    for idx, item in enumerate(precomp):
        st = tuple(x.to(device) for x in item["st"])
        X = item["X"].to(device)
        ctx48 = tuple(x.to(device) for x in item["ctx48"])
        enc = encode_stage2(model.base, model.adapter, st, X, ctx48)
        mask = item["mask"].to(device)
        design = item["design"].to(device)
        native = item["native"].to(device)
        chain_idx = item["chain_idx"].to(device)
        nat_local = native[0, chain_idx].cpu().numpy()

        # Unit-temp all-masked Potts composite NLL diagnostic
        masked_eval = torch.zeros_like(design)
        masked_eval[0, chain_idx] = True
        all_mask = torch.full_like(native, model.mask_token)
        _, p_aux = model.decode(enc, mask, all_mask, torch.zeros(1, device=device), return_potts=True)
        nll = float(potts_composite_loss(native, p_aux, masked_eval, label_smoothing=0.0).item())
        nll_all.append(nll)
        if item["subset"] == "val_v3_novel_fam":
            nll_nov.append(nll)

        for mode_name, cfg in mode_specs:
            if idx == 0:
                if cfg["kind"] == "potts_1shot":
                    model.sample_potts_1shot(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
                else:
                    model.sample_v2(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if cfg["kind"] == "potts_1shot":
                tok = model.sample_potts_1shot(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            else:
                tok = model.sample_v2(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            torch.cuda.synchronize(device)
            ms_by_mode[mode_name].append((time.perf_counter() - t0) * 1000.0)

            pred_local = tok[:, chain_idx].cpu().numpy()
            sc = sequence_recovery_and_diversity(pred_local, nat_local, item["local_pocket"])
            sc["subset"] = item["subset"]
            rows_by_mode[mode_name].append(sc)

    summary = {
        "n": len(precomp),
        "potts_nll_all": round(mean(nll_all), 5),
        "potts_nll_novel": round(mean(nll_nov), 5) if nll_nov else None,
        "gate_abs_mean": round(float(model.adapter.gate.detach().abs().mean().item()), 5),
        "potts_scale": round(float(torch.exp(model.base.potts_head.log_scale).item()), 5),
        "modes": {},
    }
    for mode_name, _ in mode_specs:
        rs = rows_by_mode[mode_name]
        nov = [r for r in rs if r["subset"] == "val_v3_novel_fam"]
        inf = [r for r in rs if r["subset"] == "val_v3_in_family"]
        summary["modes"][mode_name] = {
            "pkt_all": round(mean(r["pocket_recovery"] for r in rs), 5),
            "pkt_in": round(mean(r["pocket_recovery"] for r in inf), 5) if inf else None,
            "pkt_novel": round(mean(r["pocket_recovery"] for r in nov), 5) if nov else None,
            "chn_all": round(mean(r["chain_recovery"] for r in rs), 5),
            "pkt_div": round(mean(r["pocket_diversity"] for r in rs), 5),
            "chn_div": round(mean(r["chain_diversity"] for r in rs), 5),
            "ms_mean": round(mean(ms_by_mode[mode_name]), 2),
        }
    return summary


@torch.inference_mode()
def evaluate_general_93_modes(model, device: torch.device, *, samples: int = 10):
    """Evaluate Modes A, D, and E on General-93 (never sealed Blind!), reporting Dev-81/Rare-12/General-93."""
    model.eval()
    panel = [json.loads(l) for l in GENERAL93_PANEL.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in map(json.loads, GENERAL93_REFS.read_text(encoding="utf-8").splitlines()) if r}
    mode_specs = [
        ("mode_a_unary_3p1", dict(kind="sample_v2", use_potts=False, inside=0.28, outside=0.38, rounds=3, refine_rounds=1)),
        ("mode_e_potts_loop_3p1", dict(kind="sample_v2", use_potts=True, potts_sweeps=20, potts_temp_init=0.38, inside=0.28, outside=0.38, rounds=3, refine_rounds=1)),
        ("mode_d_potts_1shot", dict(kind="potts_1shot", inside=0.10, outside=0.15, num_sweeps=150)),
    ]
    out = {}
    for mode_name, cfg in mode_specs:
        case_rows, ms = [], []
        for idx, row in enumerate(panel):
            ref = refs[row["key"]]
            rec = load_record(Path(row["e18_input_path"]))
            feat = structure_to_feature_dict(rec, device, include_ctx48=True)
            enc = model.encode(feat)
            mask = feat["mask"]
            design = mask.bool() & feat["chain_mask"].bool()
            ch_idx = (feat["chain_labels"][0] == int(row["target_chain_label"])).nonzero().flatten()
            nat_arr = np.fromiter((AA.index(c) if c in AA else 20 for c in ref["native_sequence"]), dtype=np.int64)

            if idx == 0:
                if cfg["kind"] == "potts_1shot":
                    model.sample_potts_1shot(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
                else:
                    model.sample_v2(enc, mask, design, samples=samples, seed=idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if cfg["kind"] == "potts_1shot":
                tok = model.sample_potts_1shot(enc, mask, design, samples=samples, seed=1000 + idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            else:
                tok = model.sample_v2(enc, mask, design, samples=samples, seed=1000 + idx, use_bf16=True, **{k: v for k, v in cfg.items() if k != "kind"})
            torch.cuda.synchronize(device)
            ms.append((time.perf_counter() - t0) * 1000.0)

            pred_arr = tok[:, ch_idx].cpu().numpy()
            sc = sequence_recovery_and_diversity(pred_arr, nat_arr, ref["pocket_positions"])
            sc["test_subset"] = row["test_subset"]
            sc["modality"] = row["modality"]
            sc["ec1"] = str(row.get("primary_ec1") or row.get("ec1"))
            case_rows.append(sc)

        def agg(rs):
            ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
            return {"n": len(rs), "mean": {k: round(mean(r[k] for r in rs), 5) for k in ks}, "median": {k: round(median(r[k] for r in rs), 5) for k in ks}}

        dev81 = [r for r in case_rows if r["test_subset"] == "T1-Holdout-V3"]
        rare12 = [r for r in case_rows if r["test_subset"] == "T1-RareSupplement-V4"]
        out[mode_name] = {
            "timing_ms_mean": round(mean(ms), 2),
            "general_93": agg(case_rows),
            "dev_81": agg(dev81),
            "rare_12": agg(rare12),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data_raid2/lyzhao/v33_potts_20261214"))
    ap.add_argument("--gpu-id", type=int, default=2)
    ap.add_argument("--steps", type=int, default=55000)
    ap.add_argument("--phase2a-steps", type=int, default=35000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--k-potts", type=int, default=24)
    ap.add_argument("--potts-factors", type=int, default=20)
    ap.add_argument("--potts-edge-dim", type=int, default=128)
    ap.add_argument("--adapter-reuse-layers", type=str, default="", help="Comma-separated decoder layer indices for in-decoder adapter reuse, e.g. '1,3,5'")
    ap.add_argument("--lr-adapter", type=float, default=2.0e-4)
    ap.add_argument("--lr-potts", type=float, default=3.0e-4)
    ap.add_argument("--lr-dec", type=float, default=4.0e-5)
    ap.add_argument("--pocket-weight", type=float, default=1.6)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--potts-weight", type=float, default=0.50)
    ap.add_argument("--label-smoothing", type=float, default=0.10)
    ap.add_argument("--cat-pin-prob", type=float, default=0.20)
    ap.add_argument("--remask-prob", type=float, default=0.40)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--resume-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 8
        args.phase2a_steps = 5
        args.warmup = 2
        args.val_every = 4
        args.resume_every = 4

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(ENCODER_WEIGHTS) == EXPECTED_ENC_SHA, "Official LigandMPNN encoder SHA mismatch!"
    assert sha256_file(STAGE1_CKPT) == EXPECTED_STAGE1_SHA, "Stage-1 Base checkpoint SHA mismatch!"

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.monotonic()

    gen_pool = MmapPool(GEN_MMAP, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(ENZ_MMAP, limit=16 if args.smoke else 0)
    total_enz_res = int(enz_pool.offsets[-1, 0])
    cat_mask_mem = np.memmap(
        ENZ_MMAP / "catalytic_cores/catalytic_mask.bin", dtype=np.uint8, mode="r", shape=(total_enz_res,)
    )

    mod_boost = {"covalent": 2.0, "multi_ligand": 1.5, "organic_small_mol": 1.25}
    idx_all, w_all, idx_t1, w_t1 = [], [], [], []
    for i, m in enumerate(enz_pool.meta):
        mod = str(m.get("modality") or "")
        ec1 = str(m.get("ec1") or "")
        mult = mod_boost.get(mod, 1.0) * (1.4 if ec1 == "1" else 1.0)
        idx_all.append(i)
        w_all.append(mult)
        if int(m.get("tier") or 0) == 1:
            idx_t1.append(i)
            w_t1.append(mult)

    deck_2a = WeightedDeck(idx_all, w_all, args.seed + 1)
    deck_2b = WeightedDeck(idx_t1, w_t1, args.seed + 2)
    deck_gen = WeightedDeck(list(range(len(gen_pool))), [1.0] * len(gen_pool), args.seed + 3)

    reuse_layers = tuple(int(s.strip()) for s in args.adapter_reuse_layers.split(",") if s.strip())
    model = build_v3_stage2_model(
        device,
        ENCODER_WEIGHTS,
        STAGE1_CKPT,
        hidden_dim=192,
        num_decoder_layers=6,
        use_potts=True,
        k_potts=args.k_potts,
        potts_factors=args.potts_factors,
        potts_edge_dim=args.potts_edge_dim,
        adapter_reuse_layers=reuse_layers,
    )
    ref_model = copy.deepcopy(model.base).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    ad_params = model.adapter_parameters()
    potts_params = model.potts_parameters()
    dec_params = model.decoder_parameters()
    assert not ({id(p) for p in ad_params} & {id(p) for p in potts_params})
    assert not ({id(p) for p in potts_params} & {id(p) for p in dec_params})

    proto = {
        "stage": "V3_Potts_Stage2_SchemeE_V4_QuotaV1",
        "init_stage1_ckpt": str(STAGE1_CKPT),
        "enz_pool": str(ENZ_MMAP),
        "enz_entries": len(idx_all),
        "enz_tier1": len(idx_t1),
        "gen_entries": len(gen_pool),
        "adapter_params": sum(p.numel() for p in ad_params),
        "adapter_reuse_layers": list(reuse_layers),
        "potts_params": sum(p.numel() for p in potts_params),
        "decoder_params": sum(p.numel() for p in dec_params),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== V3-Potts Stage 2 (Scheme A/D/E) | enz={len(idx_all)} T1={len(idx_t1)} gen={len(gen_pool)} "
        f"| adapter={proto['adapter_params']:,} (reuse={list(reuse_layers)}) potts={proto['potts_params']:,} dec={proto['decoder_params']:,} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": ad_params, "lr": args.lr_adapter, "weight_decay": 0.01},
        {"params": potts_params, "lr": args.lr_potts, "weight_decay": 0.01},
        {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
    ])

    def lr_fn(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(args.warmup, 1))
        prog = min(max((step - args.warmup) / max(args.steps - args.warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    val_pre = load_val_v3_precomp(model.base, device, smoke=args.smoke)
    print(f"Precomputed val_v3={len(val_pre)} | RSS={read_rss_gb():.2f}GB", flush=True)

    v0 = evaluate_val_v3_modes(model, val_pre, device, samples=2 if args.smoke else 4)
    curve = [{"step": 0, "phase": "init_stage1", **v0}]
    print(f"[Step 0] nll_nov={v0['potts_nll_novel']} | A_nov={v0['modes']['mode_a_unary_3p1']['pkt_novel']} E_nov={v0['modes']['mode_e_potts_loop_3p1']['pkt_novel']} D_nov={v0['modes']['mode_d_potts_1shot']['pkt_novel']}", flush=True)

    best_e_nov = v0["modes"]["mode_e_potts_loop_3p1"]["pkt_novel"] or 0.0
    best_a_nov = v0["modes"]["mode_a_unary_3p1"]["pkt_novel"] or 0.0
    start_step = 0

    resume_path = out_dir / "resume.pt"
    if args.resume and resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.base.load_state_dict(ck["model"], strict=True)
        model.adapter.load_state_dict(ck["adapter"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        best_e_nov = float(ck.get("best_e_nov", best_e_nov))
        best_a_nov = float(ck.get("best_a_nov", best_a_nov))
        curve = ck.get("curve", curve)
        print(f"Resumed cleanly from step {start_step}", flush=True)

    quota_pattern = [True] * 15 + [False] * 5
    q_ptr = start_step * args.batch_size
    ce_buf, pt_buf, kl_buf = [], [], []
    t_log = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard(args.gpu_id, 78, 68)
        in_phase2b = step > args.phase2a_steps
        model.train()

        optimizer.zero_grad(set_to_none=True)
        step_ce = step_pt = step_kl = 0.0
        pt_count = 0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, ctx48, mask, native, valid, cat_pin, meta = fetch_pool_item_48(
                    enz_pool, idx, device, jitter_sigma=jitter, generator=gen, cat_mask_mem=cat_mask_mem
                )
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
            else:
                idx = deck_gen.next()
                feat, ctx48, mask, native, valid, cat_pin, meta = fetch_pool_item_48(
                    gen_pool, idx, device, jitter_sigma=0.0, generator=gen, cat_mask_mem=None
                )
                sw = 1.0

            with torch.no_grad():
                st = model.encode_static(feat)
            enc = encode_stage2(model.base, model.adapter, st, feat["X"], ctx48)
            loss, c_val, p_val, k_val = compute_stage2_potts_loss(
                model,
                ref_model,
                st,
                enc,
                mask,
                native,
                valid,
                cat_pin,
                device=device,
                is_enzyme=is_enz,
                pocket_weight=args.pocket_weight,
                kl_weight=args.kl_weight,
                potts_weight=args.potts_weight,
                cat_pin_prob=args.cat_pin_prob,
                remask_prob=args.remask_prob,
                label_smoothing=args.label_smoothing,
                generator=gen,
            )
            (loss * sw / args.batch_size).backward()
            step_ce += c_val / args.batch_size
            step_kl += k_val / args.batch_size
            if p_val > 0.0:
                step_pt += p_val
                pt_count += 1

        if args.smoke and step == 1:
            gns = [math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in g if p.grad is not None)) for g in (ad_params, potts_params, dec_params)]
            assert all(g > 0.0 for g in gns), f"Zero grad detected in {gns}"
            print(f"[SMOKE GRAD OK] ad={gns[0]:.4f} potts={gns[1]:.4f} dec={gns[2]:.4f} VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

        torch.nn.utils.clip_grad_norm_(ad_params + potts_params + dec_params, 1.0)
        optimizer.step()
        scheduler.step()
        ce_buf.append(step_ce)
        kl_buf.append(step_kl)
        if pt_count > 0:
            pt_buf.append(step_pt / pt_count)

        if step == 1 or step % 1000 == 0 or step == args.phase2a_steps or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(ce_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V4"
            pt_mean = mean(pt_buf) if pt_buf else 0.0
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[step {step:5d}/{args.steps} {phase_tag}] ce={mean(ce_buf):.4f} potts={pt_mean:.4f} kl={mean(kl_buf):.4f} "
                f"scale={float(torch.exp(model.base.potts_head.log_scale.detach())):.4f} "
                f"speed={rate:.2f} it/s RSS={read_rss_gb():.1f}GB VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB "
                f"T={gpu_temp_c(args.gpu_id)}C ETA={eta_h:.2f}h",
                flush=True,
            )
            ce_buf.clear()
            pt_buf.clear()
            kl_buf.clear()
            t_log = time.monotonic()

        if step % args.resume_every == 0:
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save({
                "step": step,
                "model": {k: v.cpu() for k, v in model.base.state_dict().items()},
                "adapter": {k: v.cpu() for k, v in model.adapter.state_dict().items()},
                "potts_cfg": model.base.potts_config(),
                "adapter_cfg": model.adapter.config(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_e_nov": best_e_nov,
                "best_a_nov": best_a_nov,
                "curve": curve,
            }, tmp)
            tmp.replace(resume_path)

        if step == args.phase2a_steps:
            model.save_checkpoint(out_dir / f"stage2_potts_phase2a_{step}.pt")

        if step % args.val_every == 0 or step == args.steps:
            phase_tag = "2B-T1" if in_phase2b else "2A-V4"
            rv3 = evaluate_val_v3_modes(model, val_pre, device, samples=2 if args.smoke else 4)
            curve.append({"step": step, "phase": phase_tag, **rv3})
            (out_dir / "val_v3_modes_curve.json").write_text(json.dumps(curve, indent=2) + "\n", encoding="utf-8")
            ma, me, md = rv3["modes"]["mode_a_unary_3p1"], rv3["modes"]["mode_e_potts_loop_3p1"], rv3["modes"]["mode_d_potts_1shot"]
            print(
                f"  >>> [VAL step={step:5d} {phase_tag}] nll_nov={rv3['potts_nll_novel']:.4f} | "
                f"A(nov={ma['pkt_novel']*100:.2f}%, {ma['ms_mean']:.0f}ms) | "
                f"E(nov={me['pkt_novel']*100:.2f}%, div={me['pkt_div']*100:.2f}%, {me['ms_mean']:.0f}ms) | "
                f"D(nov={md['pkt_novel']*100:.2f}%, div={md['pkt_div']*100:.2f}%, {md['ms_mean']:.0f}ms)",
                flush=True,
            )
            if (me["pkt_novel"] or 0.0) > best_e_nov:
                best_e_nov = me["pkt_novel"]
                model.save_checkpoint(out_dir / "stage2_potts_best_e_novel.pt")
            if (ma["pkt_novel"] or 0.0) > best_a_nov:
                best_a_nov = ma["pkt_novel"]
                model.save_checkpoint(out_dir / "stage2_potts_best_a_novel.pt")

    enc_ok = verify_encoder_frozen(model, ENCODER_WEIGHTS)
    assert enc_ok, "Official LigandMPNN encoder changed unexpectedly!"
    last_path = model.save_checkpoint(out_dir / "stage2_potts_last.pt")

    if args.smoke:
        print(f"=== V3-POTTS SMOKE PASSED CLEANLY (encoder_bitwise_unchanged={enc_ok}) ===", flush=True)
        return

    del ref_model
    torch.cuda.empty_cache()

    print("\n=== Post-Training Eval: General-93 (Dev-81 + Rare-12) across Modes A / D / E ===", flush=True)
    gen93_res = evaluate_general_93_modes(model, device, samples=10)
    final_report = {
        "stage": "V3_Potts_Stage2_SchemeE_V4_QuotaV1",
        "encoder_bitwise_unchanged": enc_ok,
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "general_93_modes": gen93_res,
    }
    (out_dir / "stage2_potts_final_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"=== COMPLETE ({final_report['elapsed_hours']}h) -> {out_dir / 'stage2_potts_final_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
