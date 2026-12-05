#!/usr/bin/env python3
"""Formal Stage 2 Training: LigandChorus-V3-Stage2-Enzyme (Enzyme Catalytic Specialization).

Strict Two-Stage Architecture & Protocol (starting from locked Stage-1 Base stage1_last.pt):
  - Official LigandMPNN encoder (128d, native ctx=25): 100% BITWISE FROZEN (asserted at completion).
  - Stage-1 192d x 6L parallel decoder: initialized from locked stage1_last.pt, trained gently (lr_dec=3e-5).
  - Zero-Init Shell-Gated 48-Atom CatalyticShellAdapter (192d, 4 heads, ~305k params): freshly trained
    at full lr_ad=2e-4, strictly masked to active-site shell residues (shell == True).
    -> Step 0 is 100% BITWISE IDENTICAL to locked Stage-1 Base!
  - Non-Pocket Forward KL Anchor (kl_weight=0.25) against frozen Stage-1 Base decoder on (~shell) masked
    residues: preserves Stage-1 general folding & NonEnz-60 while allowing zero-constraint enzyme specialization
    on active-site shell residues!
  - Two-Phase Enzyme Curriculum (50,000 steps, batch_size=4, ~3.5-4.0h on RTX 5090 GPU 2):
      Phase 2A (steps 1..35,000): 75% Enzyme V3 (31,634; AlphaFill tier=2 jitter 0.15A; targeted mild
        modality/EC boost: covalent x2.0, multi_ligand x1.5, organic_small_mol x1.25, EC1 x1.4) + 25% Clean Plan A.
      Phase 2B (steps 35,001..50,000): Pure Tier-1 Experimental Crystal Polish (75% Tier-1 crystal enzymes
        12,423, ZERO jitter + 25% Clean Plan A) with cosine-annealed low lr.
  - Post-Training Auto-Evaluation (NEVER touches sealed EnzBench-Blind!):
      1) Expanded-grid dual-mode diversity-matched calibration on val128 (3+1 sb=0 AND 8+2 sb=-0.15)
      2) Full EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz + modality/EC breakdown + timings)
      3) Full 109-enzyme ESMFold refolding (<=550 aa, fold-k=2, seed=1000) vs AR / V2.3 / Stage 1!
"""

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, EsmForProteinFolding

THIS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(THIS_DIR)]

from train_v3_stage1_base import (
    AA,
    AR_REF_CHN_DIV,
    AR_REF_PKT_DIV,
    DEVICE,
    ENCODER_WEIGHTS,
    ENZBENCH_DIR,
    ESMFOLD_DIR,
    EXPECTED_ENC_SHA,
    GEN_MMAP,
    PLANA_DIR,
    PREV_ESMFOLD_8P2W,
    PREV_ESMFOLD_AR_V23,
    SEED_BASE,
    SHARD_ROOT,
    V3_ROOT,
    VAL_V3_RESOLVED,
    MmapPool,
    RecordStore,
    aggregate_report,
    fold_sequence,
    gpu2_temp_c,
    load_record,
    load_validation,
    manifest_entries,
    read_rss_gb,
    score_fold_vs_native,
    score_panel,
    sha256_file,
    structure_to_feature_dict,
    targeted_training_entries,
    thermal_guard,
    tokens_to_sequence,
    val_metrics,
    vectorized_feature_dict,
)
from v3_stage2_model import (
    ADAPTER_CTX_ATOMS,
    build_v3_stage2_from_stage1,
    encode_stage2,
    extract_48_ligand_context,
)

ENZ_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v3_31634")
STAGE1_CKPT = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L/stage1_last.pt")
EXPECTED_STAGE1_SHA = "363f26b7bda9adf72fcb68ddabfdeb1230cd03a37c23d9933adceaa9c389ab74"
STAGE1_CALFIX_ESMFOLD = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L/esmfold_109_stage1_8p2_calfix.per_case.jsonl")
STAGE1_RAW_ESMFOLD = Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L/esmfold_109_stage1_8p2.per_case.jsonl")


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


def fetch_pool_item_48(pool: MmapPool, idx: int, *, jitter_sigma: float = 0.0, generator=None):
    raw_i = pool.indices[idx]
    m = pool.meta[idx]
    r0, a0 = int(pool.offsets[raw_i, 0]), int(pool.offsets[raw_i, 1])
    r1, a1 = int(pool.offsets[raw_i + 1, 0]), int(pool.offsets[raw_i + 1, 1])

    X = torch.from_numpy(np.array(pool.X[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    S = torch.from_numpy(np.array(pool.S[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.long)
    rm = torch.from_numpy(np.array(pool.rm[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    cl = torch.from_numpy(np.array(pool.cl[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.long)
    lm = torch.from_numpy(np.array(pool.lm[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.bool).unsqueeze(0)
    Y = torch.from_numpy(np.array(pool.Y[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    Yt = torch.from_numpy(np.array(pool.Yt[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.long)

    if jitter_sigma > 0.0 and int(m.get("tier") or 0) == 2 and Y.shape[0] > 0:
        noise = torch.randn(Y.shape, device=DEVICE, dtype=torch.float32, generator=generator)
        Y = Y + jitter_sigma * noise

    if Y.shape[0] > 0:
        feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=25)
    else:
        feat = vectorized_feature_dict(
            X, S,
            torch.zeros(1, 3, device=DEVICE), torch.zeros(1, device=DEVICE, dtype=torch.long),
            rm, cl, num_ligand_atoms=25,
        )
        feat["Y_m"].zero_()

    ctx48 = extract_48_ligand_context(feat["X"], Y, Yt)
    mask = feat["mask"]
    native = feat["S"]
    valid = mask.bool() & lm & (native >= 0) & (native < 20)
    if not bool(valid.any()):
        valid = mask.bool() & (native >= 0) & (native < 20)
    return feat, ctx48, mask, native, valid, m


def compute_stage2_loss(
    model,
    ref_model,
    static_enc,
    encoded,
    mask,
    native,
    valid,
    *,
    is_enzyme: bool,
    pocket_weight: float,
    kl_weight: float,
    remask_prob: float,
    generator: torch.Generator,
):
    """High-context biased masked CE + self-conditioned remask + non-pocket forward KL anchor to Stage-1 Base."""
    shell = encoded[4]
    pw = pocket_weight if is_enzyme else 1.0
    do_remask = float(torch.rand((), device=DEVICE, generator=generator).item()) < remask_prob

    if not do_remask:
        if float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.5:
            t_base = float(torch.rand((), device=DEVICE, generator=generator).item())
        else:
            t_base = 0.30 + 0.65 * float(torch.rand((), device=DEVICE, generator=generator).item())

        use_aniso = bool((shell & valid).any()) and (float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.5)
        if use_aniso:
            p_out = min(max(t_base + 0.15, 0.0), 1.0)
            p_shell = min(max(t_base - 0.15, 0.0), 1.0)
            p_keep = torch.where(shell, torch.full_like(mask, p_shell), torch.full_like(mask, p_out))
        else:
            p_keep = torch.full_like(mask, t_base)

        u = torch.rand(native.shape, device=DEVICE, generator=generator)
        keep = valid & (u < p_keep)
        masked = valid & ~keep
        if not bool(masked.any()):
            first_v = valid & (valid.long().cumsum(dim=1) == 1)
            masked = first_v
            keep = valid & ~masked
        noisy = native.masked_fill(~keep, model.mask_token)
        clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
        logits = model.decode(encoded, mask, noisy, clock).float()

        ce_tok = F.cross_entropy(logits[masked], native[masked], reduction="none")
        tok_w = torch.where(shell[masked], pw, 1.0)
        ce_loss = (ce_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-6)

        kl_loss = torch.zeros((), device=DEVICE)
        non_shell_m = masked & ~shell
        if kl_weight > 0.0 and bool(non_shell_m.any()):
            with torch.no_grad():
                ref_enc = ref_model.apply_vcb(static_enc)
                ref_logits = ref_model.decode(ref_enc, mask, noisy, clock).float()
                ref_probs = ref_logits[non_shell_m].softmax(dim=-1)
            cur_logp = F.log_softmax(logits[non_shell_m], dim=-1)
            kl_loss = F.kl_div(cur_logp, ref_probs, reduction="batchmean")

        return ce_loss + kl_weight * kl_loss, float(ce_loss.item()), float(kl_loss.item())

    # Self-conditioned remask polish branch
    t0 = 0.35 + 0.55 * float(torch.rand((), device=DEVICE, generator=generator).item())
    u0 = torch.rand(native.shape, device=DEVICE, generator=generator)
    keep0 = valid & (u0 < t0)
    masked0 = valid & ~keep0
    if not bool(masked0.any()):
        first_v = valid & (valid.long().cumsum(dim=1) == 1)
        masked0 = first_v
        keep0 = valid & ~masked0
    noisy0 = native.masked_fill(~keep0, model.mask_token)
    clock0 = keep0.sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    with torch.no_grad():
        enc_det = tuple(x.detach() if torch.is_tensor(x) else x for x in encoded)
        logits0 = model.decode(enc_det, mask, noisy0, clock0).float()
        probs0 = logits0.softmax(dim=-1)
        samp_probs = (logits0 / 0.28).softmax(dim=-1)
        sampled0 = torch.multinomial(samp_probs[masked0], 1, generator=generator).flatten()
        cand = noisy0.clone()
        cand[masked0] = sampled0

        chosen_p = probs0.gather(-1, cand.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        n_valid = int(valid.sum().item())
        r_frac = 0.12 + 0.25 * float(torch.rand((), device=DEVICE, generator=generator).item())
        k_remask = max(1, min(n_valid, int(round(n_valid * r_frac))))
        ranks = chosen_p.masked_fill(~valid, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
        to_remask = valid & (ranks < k_remask)
        noisy1 = cand.masked_fill(to_remask, model.mask_token)
        noisy1 = noisy1.masked_fill(~valid, model.mask_token)
        clock1 = (valid & ~to_remask).sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    logits1 = model.decode(encoded, mask, noisy1, clock1).float()
    ce_all = F.cross_entropy(logits1[valid], native[valid], reduction="none")
    bw = torch.where(to_remask[valid], 1.0, 0.3) * torch.where(shell[valid], pw, 1.0)
    ce_loss = (ce_all * bw).sum() / bw.sum().clamp_min(1e-6)

    kl_loss = torch.zeros((), device=DEVICE)
    non_shell_m = to_remask & ~shell
    if kl_weight > 0.0 and bool(non_shell_m.any()):
        with torch.no_grad():
            ref_enc = ref_model.apply_vcb(static_enc)
            ref_logits = ref_model.decode(ref_enc, mask, noisy1, clock1).float()
            ref_probs = ref_logits[non_shell_m].softmax(dim=-1)
        cur_logp = F.log_softmax(logits1[non_shell_m], dim=-1)
        kl_loss = F.kl_div(cur_logp, ref_probs, reduction="batchmean")

    return ce_loss + kl_weight * kl_loss, float(ce_loss.item()), float(kl_loss.item())


def load_val128_with_48(smoke: bool = False):
    ds_meta = json.loads((PLANA_DIR / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = PLANA_DIR / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = PLANA_DIR / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = PLANA_DIR / ds_meta["partitions"]["validation"]["targets"]
    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, SHARD_ROOT)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)
    if smoke:
        cases, val_keys = cases[:4], val_keys[:4]

    entry_by_key = {e["key"]: e for e in manifest_entries(enzyme_combined)}
    ctx48_list = []
    for k, c in zip(val_keys, cases):
        rec = store.read(entry_by_key[k])
        Y_g = torch.as_tensor(rec["Y"], dtype=torch.float32)
        Yt_g = torch.as_tensor(rec["Y_t"], dtype=torch.long)
        if "Y_m" in rec:
            ym_g = torch.as_tensor(rec["Y_m"], dtype=torch.float32) > 0.5
            Y_g, Yt_g = Y_g[ym_g], Yt_g[ym_g]
        ctx48_list.append(extract_48_ligand_context(c.features["X"], Y_g, Yt_g))
    return cases, val_keys, ctx48_list


def load_val_v3_with_48(smoke: bool = False):
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        in_r = [r for r in rows if r.get("val_subset") == "val_v3_in_family"][:3]
        nv_r = [r for r in rows if r.get("val_subset") == "val_v3_novel_fam"][:3]
        rows = in_r + nv_r
    out = []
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
        sm = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long)) & (native >= 0) & (native < 20)
        pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(sm[0, int(p)])]
        out.append({
            "key": r["key"], "subset": r["val_subset"], "modality": r.get("modality", "unknown"),
            "feat": feat, "ctx48": ctx48, "score_mask": sm[0], "pocket_p": torch.tensor(pos, dtype=torch.long),
        })
    return out


@torch.inference_mode()
def precompute_val_static_s2(model, cases_list, *, is_val128: bool, ctx48_list=None):
    out = []
    for i, c in enumerate(cases_list):
        feat = c.features if is_val128 else c["feat"]
        ctx48 = ctx48_list[i] if is_val128 else c["ctx48"]
        f_gpu = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in feat.items()}
        st = model.encode_static(f_gpu)
        out.append({
            "st": tuple(x.detach().cpu() for x in st),
            "X": feat["X"],
            "ctx48": ctx48,
            "mask": feat["mask"],
            "design": feat["mask"].bool() & feat["chain_mask"].bool(),
            "native": feat["S"],
            "chain_m": c.chain_mask[0] if is_val128 else c["score_mask"],
            "pocket_p": c.pocket_positions if is_val128 else c["pocket_p"],
            "subset": "val128" if is_val128 else c["subset"],
            "modality": "val128" if is_val128 else c["modality"],
        })
    return out


@torch.inference_mode()
def eval_panel_s2(model, adapter, precomp, *, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True):
    model.eval()
    adapter.eval()
    pairs = torch.triu_indices(10, 10, offset=1, device=DEVICE)
    rows, loo_all, loo_nov = [], [], []
    if with_loo:
        torch.cuda.empty_cache()
    for idx, item in enumerate(precomp):
        st = tuple(x.to(DEVICE) for x in item["st"])
        X = item["X"].to(DEVICE)
        ctx48 = tuple(x.to(DEVICE) for x in item["ctx48"])
        enc = encode_stage2(model, adapter, st, X, ctx48)
        mask = item["mask"].to(DEVICE)
        design = item["design"].to(DEVICE)
        native = item["native"].to(DEVICE)
        chain_m = item["chain_m"].to(DEVICE)
        pocket_p = item["pocket_p"].to(DEVICE)

        pred = model.sample_v2(
            enc, mask, design, samples=10,
            inside=inside, outside=outside, rounds=rounds, refine_rounds=refine,
            remask_frac=0.20, shell_bonus=sb, seed=idx,
        )
        m = val_metrics(pred, native, chain_m, pocket_p, pairs)
        rows.append({**m, "subset": item["subset"], "modality": item["modality"]})

        if with_loo:
            P = int(pocket_p.numel())
            L_cur = int(mask.shape[-1])
            loo_chunk = 16 if L_cur <= 600 else (4 if L_cur <= 1400 else 2)
            h_V, h_E, E_idx, vcb_emb, shell = enc
            t_val = max(int(chain_m.sum().item()) - 1, 0) / max(int(chain_m.sum().item()), 1)
            chunks = []
            for s0 in range(0, P, loo_chunk):
                s1 = min(P, s0 + loo_chunk)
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
                logits_loo = model.decode(enc_loo, mask.expand(k, -1), seq_loo, torch.full((k,), t_val, device=DEVICE))
                chunks.append(logits_loo[torch.arange(k, device=DEVICE), sub_p].argmax(-1))
            sc = float((torch.cat(chunks, dim=0) == native[0, pocket_p]).float().mean().item())
            loo_all.append(sc)
            if item["subset"] == "val_v3_novel_fam":
                loo_nov.append(sc)

    ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    res = {
        "n": len(rows),
        "mean": {k: round(mean(r[k] for r in rows), 5) for k in ks},
        "median": {k: round(median(r[k] for r in rows), 5) for k in ks},
        "gate_abs_mean": round(float(adapter.gate.detach().abs().mean().item()), 5),
    }
    if with_loo and loo_all:
        res["oracle_loo_mean"] = round(mean(loo_all), 5)
    if loo_nov:
        res["oracle_loo_novel_mean"] = round(mean(loo_nov), 5)
    inf = [r for r in rows if r["subset"] == "val_v3_in_family"]
    nov = [r for r in rows if r["subset"] == "val_v3_novel_fam"]
    if inf:
        res["in_family_pkt_mean"] = round(mean(r["pocket_recovery"] for r in inf), 5)
    if nov:
        res["novel_fam_pkt_mean"] = round(mean(r["pocket_recovery"] for r in nov), 5)
    by_mod = defaultdict(list)
    for r in rows:
        by_mod[r["modality"]].append(r["pocket_recovery"])
    if "val128" not in by_mod:
        res["by_modality_pkt_mean"] = {k: round(mean(v), 5) for k, v in sorted(by_mod.items())}
    return res


@torch.inference_mode()
def calibrate_dual_mode_s2(model, adapter, val128_pre):
    """Expanded diversity-matched calibration grid guaranteeing feasible > 0 for BOTH 3+1 and 8+2!"""
    out = {}
    specs = [
        ("mode_3p1", 3, 1, 0.0, [0.24, 0.26, 0.28, 0.30, 0.32], [0.32, 0.35, 0.38, 0.41, 0.44]),
        ("mode_8p2", 8, 2, -0.15, [0.20, 0.22, 0.24, 0.26, 0.28], [0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36]),
    ]
    for mode_name, rounds, refine, sb, t_ins, t_outs in specs:
        cands = []
        for ti in t_ins:
            for to in t_outs:
                r = eval_panel_s2(model, adapter, val128_pre, inside=ti, outside=to, rounds=rounds, refine=refine, sb=sb, with_loo=False)
                pg = abs(r["mean"]["pocket_diversity"] - AR_REF_PKT_DIV) * 100.0
                cg = abs(r["mean"]["chain_diversity"] - AR_REF_CHN_DIV) * 100.0
                mg = max(pg, cg)
                cands.append({
                    "inside": ti, "outside": to,
                    "pkt_mean": r["mean"]["pocket_recovery"],
                    "pkt_med": r["median"]["pocket_recovery"],
                    "chn_mean": r["mean"]["chain_recovery"],
                    "pkt_div": r["mean"]["pocket_diversity"],
                    "chn_div": r["mean"]["chain_diversity"],
                    "max_gap_pp": round(mg, 3),
                    "within_one_pp": mg <= 1.0,
                })
        feasible = [c for c in cands if c["within_one_pp"]]
        best = max(feasible, key=lambda x: x["pkt_mean"]) if feasible else min(cands, key=lambda x: x["max_gap_pp"])
        out[mode_name] = {"selected": best, "n_feasible": len(feasible), "all": cands}
        print(
            f"  [Calib {mode_name}] T={best['inside']}/{best['outside']} pkt={best['pkt_mean']*100:.2f}% "
            f"chn={best['chn_mean']*100:.2f}% pdiv={best['pkt_div']*100:.2f}% cdiv={best['chn_div']*100:.2f}% "
            f"max_gap={best['max_gap_pp']:.2f}pp (feasible={len(feasible)})",
            flush=True,
        )
    return out


@torch.inference_mode()
def evaluate_enzbench_dev_s2(model, adapter, *, inside, outside, rounds, refine, sb):
    model.eval()
    adapter.eval()
    panel = [json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in (json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    pairs = np.triu_indices(10, k=1)

    # Warmup
    w_rec = load_record(Path(panel[0]["e18_input_path"]))
    w_feat = structure_to_feature_dict(w_rec, DEVICE, num_ligand_atoms=25)
    wY = torch.as_tensor(w_rec["Y"], dtype=torch.float32, device=DEVICE)
    wYt = torch.as_tensor(w_rec["Y_t"], dtype=torch.long, device=DEVICE)
    if "Y_m" in w_rec:
        wm = torch.as_tensor(w_rec["Y_m"], dtype=torch.float32, device=DEVICE) > 0.5
        wY, wYt = wY[wm], wYt[wm]
    w_ctx48 = extract_48_ligand_context(w_feat["X"], wY, wYt)
    w_enc = encode_stage2(model, adapter, model.encode_static(w_feat), w_feat["X"], w_ctx48)
    _ = model.sample_v2(w_enc, w_feat["mask"], w_feat["mask"].bool() & w_feat["chain_mask"].bool(), samples=10, inside=inside, outside=outside, rounds=rounds, refine_rounds=refine, remask_frac=0.20, shell_bonus=sb, seed=0)
    torch.cuda.synchronize()

    enz_rows, nonenz_rows, tot_ms = [], [], []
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
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ctx48 = extract_48_ligand_context(feat["X"], Y_g, Yt_g)
        enc = encode_stage2(model, adapter, model.encode_static(feat), feat["X"], ctx48)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tok = model.sample_v2(enc, feat["mask"], design, samples=10, inside=inside, outside=outside, rounds=rounds, refine_rounds=refine, remask_frac=0.20, shell_bonus=sb, seed=SEED_BASE + idx)
        torch.cuda.synchronize()
        tot_ms.append((time.perf_counter() - t0) * 1000.0)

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
        return {"n": len(rs), "median": {k: round(median(x[k] for x in rs), 5) for k in ks}, "mean": {k: round(mean(x[k] for x in rs), 5) for k in ks}}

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
        "timing_ms_mean": round(mean(tot_ms), 2),
        "timing_ms_median": round(median(tot_ms), 2),
        "speedup_vs_ar_985_82ms": round(985.82 / mean(tot_ms), 2),
        "enzyme_dev_all81": agg(enz_rows),
        "enzyme_dev_post_lmpnn_12": agg(post12),
        "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
        "by_ec1": {k: agg(v) for k, v in sorted(by_ec.items())},
        "nonenzyme_60": {**agg(nonenz_rows), "pocket_macro_7fam_med": nonenz_macro},
    }


def evaluate_esmfold_109_s2(model, adapter, val128_cases, val128_keys, val128_ctx48, out_dir: Path, *, inside, outside, rounds=8, refine=2, sb=-0.15):
    print(f"\n=== 109-Enzyme ESMFold for Stage-2 Enzyme (8+2, T={inside}/{outside}, sb={sb}) ===", flush=True)
    case_bank = []
    for i, case in enumerate(val128_cases):
        cm = case.chain_mask[0]
        pos_idx = torch.nonzero(cm.bool(), as_tuple=False).flatten()
        L = int(pos_idx.numel())
        if L > 550:
            continue
        pos_list = pos_idx.tolist()
        g2l = {gp: li for li, gp in enumerate(pos_list)}
        local_pocket = [g2l[int(p)] for p in case.pocket_positions.tolist() if int(p) in g2l]
        wt_tok = case.features["S"][0, pos_idx].numpy()
        native_ca = case.features["X"][0, pos_idx, 1, :].numpy().astype(np.float32)
        case_bank.append({"orig_idx": i, "key": val128_keys[i], "length": L, "wt_seq": tokens_to_sequence(wt_tok), "native_ca": native_ca, "local_pocket": local_pocket, "pos_idx": pos_idx, "case": case, "ctx48": val128_ctx48[i], "seqs": []})

    model.eval()
    adapter.eval()
    with torch.inference_mode():
        for rec in case_bank:
            feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
            ctx48 = tuple(x.to(DEVICE) for x in rec["ctx48"])
            enc = encode_stage2(model, adapter, model.encode_static(feat), feat["X"], ctx48)
            design = feat["mask"].bool() & feat["chain_mask"].bool()
            tok = model.sample_v2(enc, feat["mask"], design, samples=10, inside=inside, outside=outside, rounds=rounds, refine_rounds=refine, remask_frac=0.20, shell_bonus=sb, seed=1000 + rec["orig_idx"])
            sub = tok[:2, rec["pos_idx"].to(DEVICE)].cpu().numpy()
            rec["seqs"] = [tokens_to_sequence(row) for row in sub]
    for r in case_bank:
        r.pop("case", None)
        r.pop("pos_idx", None)
        r.pop("ctx48", None)

    model.cpu()
    adapter.cpu()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
    esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
    esmfold.esm = esmfold.esm.half()
    esmfold.trunk.set_chunk_size(64)
    esmfold = esmfold.to(DEVICE).eval()

    jsonl_path = out_dir / "esmfold_109_stage2_8p2.per_case.jsonl"
    done_by_key = {}
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for idx_p, rec in enumerate(case_bank, start=1):
            thermal_guard(78, 68)
            cand_scores = []
            for seq in rec["seqs"]:
                pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, DEVICE, base_chunk_size=64)
                cand_scores.append(score_fold_vs_native(pred_ca, plddt, rec["native_ca"], seq, rec["wt_seq"], rec["local_pocket"]))
            m_keys = list(cand_scores[0].keys())
            out_row = {
                "key": rec["key"], "orig_idx": rec["orig_idx"], "length": rec["length"], "pocket_size": len(rec["local_pocket"]),
                "models": {"v3_stage2_enzyme_8p2": {"samples": cand_scores, "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys}}},
            }
            fout.write(json.dumps(out_row) + "\n")
            fout.flush()
            done_by_key[rec["key"]] = out_row
            if idx_p == 1 or idx_p % 25 == 0 or idx_p == len(case_bank):
                m = out_row["models"]["v3_stage2_enzyme_8p2"]["mean"]
                print(f"  [ESMFold {idx_p}/{len(case_bank)}] {rec['key']} scTM={m['scTM']:.3f} scRMSD={m['scRMSD']:.2f} T={gpu2_temp_c()}C", flush=True)

    prev_map = defaultdict(dict)
    for src in (PREV_ESMFOLD_AR_V23, PREV_ESMFOLD_8P2W, STAGE1_RAW_ESMFOLD, STAGE1_CALFIX_ESMFOLD):
        if src.exists():
            for ln in src.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    pr = json.loads(ln)
                    prev_map[pr["key"]].update(pr["models"])

    merged = []
    for rec in case_bank:
        k = rec["key"]
        md = dict(done_by_key[k]["models"])
        md.update(prev_map.get(k, {}))
        merged.append({"key": k, "length": rec["length"], "models": md})

    order = [m for m in ["v2_3_200k", "v2_3_8p2_sbm15_warm", "v3_stage1_base_8p2_calfix", "v3_stage2_enzyme_8p2", "official_ligandmpnn_ar"] if m in merged[0]["models"]]
    summary = aggregate_report(merged, order, "official_ligandmpnn_ar")
    for m in order:
        s = summary[m]
        print(
            f"  {m:26s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pLDDT={s['pLDDT']['mean']:.2f} scRMSD<=2A={s['pass_scRMSD_2A']['mean']*100:.2f}% "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )
    return {"n_enzymes": len(merged), "order": order, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_enzyme_spec_192d6L"))
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--phase2a-steps", type=int, default=35000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-adapter", type=float, default=2.0e-4)
    ap.add_argument("--lr-dec", type=float, default=3.0e-5)
    ap.add_argument("--pocket-weight", type=float, default=1.6)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--remask-prob", type=float, default=0.40)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--resume-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 8
        args.phase2a_steps = 5
        args.warmup = 2
        args.val_every = 4
        args.resume_every = 4

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(ENCODER_WEIGHTS) == EXPECTED_ENC_SHA, "Official LigandMPNN encoder SHA mismatch!"
    assert sha256_file(STAGE1_CKPT) == EXPECTED_STAGE1_SHA, "Stage-1 Base checkpoint SHA mismatch!"

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    t0 = time.monotonic()

    gen_pool = MmapPool(GEN_MMAP, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(ENZ_MMAP, limit=16 if args.smoke else 0)

    # Targeted mild modality/EC balancing directly motivated by Stage-1 zero-enzyme profile
    mod_boost = {"covalent": 2.0, "multi_ligand": 1.5, "organic_small_mol": 1.25}
    idx_all, w_all, idx_t1, w_t1 = [], [], [], []
    for i, m in enumerate(enz_pool.meta):
        mod = str(m.get("modality") or "")
        ec1 = str(m.get("ec1") or "")
        mult = mod_boost.get(mod, 1.0)
        if ec1 == "1":
            mult *= 1.4
        idx_all.append(i)
        w_all.append(mult)
        if int(m.get("tier") or 0) == 1:
            idx_t1.append(i)
            w_t1.append(mult)

    deck_2a = WeightedDeck(idx_all, w_all, args.seed + 1)
    deck_2b = WeightedDeck(idx_t1, w_t1, args.seed + 2)
    deck_gen = WeightedDeck(list(range(len(gen_pool))), [1.0] * len(gen_pool), args.seed + 3)

    model, adapter = build_v3_stage2_from_stage1(DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6)
    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}

    # Frozen Stage-1 Base decoder copy for non-pocket forward KL anti-forgetting anchor (~16 MB VRAM!)
    ref_model = copy.deepcopy(model).to(DEVICE)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    dec_params = list(model.decoder_parameters())
    ad_params = list(adapter.parameters())
    n_dec = sum(p.numel() for p in dec_params)
    n_ad = sum(p.numel() for p in ad_params)

    proto = {
        "stage": "V3_Stage2_Enzyme_Specialization",
        "init_stage1_ckpt": str(STAGE1_CKPT),
        "init_stage1_sha256": EXPECTED_STAGE1_SHA,
        "encoder_sha256": EXPECTED_ENC_SHA,
        "encoder_frozen": True,
        "adapter_ctx_atoms": ADAPTER_CTX_ATOMS,
        "adapter_params": n_ad,
        "decoder_params": n_dec,
        "curriculum": {
            "phase2a": f"1..{args.phase2a_steps}: 75% Enzyme V3 ({len(idx_all)}, tier2 jitter=0.15A, mod_boost={mod_boost}, EC1=1.4x) + 25% Clean Plan A",
            "phase2b": f"{args.phase2a_steps+1}..{args.steps}: 75% Pure Tier-1 Crystal Enzymes ({len(idx_t1)}, jitter=0) + 25% Clean Plan A",
        },
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== Stage 2 Enzyme Specialization | init=stage1_last | enz={len(idx_all)} T1={len(idx_t1)} gen={len(gen_pool)} "
        f"| adapter={n_ad:,} (lr={args.lr_adapter:.1e}) dec={n_dec:,} (lr={args.lr_dec:.1e}) kl_non_shell={args.kl_weight} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": ad_params, "lr": args.lr_adapter, "weight_decay": 0.01},
        {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
    ])

    def lr_fn(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(args.warmup, 1))
        prog = min(max((step - args.warmup) / max(args.steps - args.warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

    val128_cases, val128_keys, val128_ctx48 = load_val128_with_48(smoke=args.smoke)
    valv3_cases = load_val_v3_with_48(smoke=args.smoke)
    val128_pre = precompute_val_static_s2(model, val128_cases, is_val128=True, ctx48_list=val128_ctx48)
    valv3_pre = precompute_val_static_s2(model, valv3_cases, is_val128=False)
    print(f"Precomputed validation static + 48-atom ctx: val128={len(val128_pre)}, val_v3={len(valv3_pre)} | RSS={read_rss_gb():.2f} GB", flush=True)

    # Step 0 check (must be bitwise identical to Stage-1 Base!)
    v0_v3 = eval_panel_s2(model, adapter, valv3_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
    v0_128 = eval_panel_s2(model, adapter, val128_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
    print(
        f"[Step 0 BITWISE STAGE-1 BASE] val_v3 pkt={v0_v3['mean']['pocket_recovery']*100:.2f}% "
        f"in={v0_v3.get('in_family_pkt_mean',0)*100:.2f}% nov={v0_v3.get('novel_fam_pkt_mean',0)*100:.2f}% "
        f"chn={v0_v3['mean']['chain_recovery']*100:.2f}% loo={v0_v3.get('oracle_loo_mean',0)*100:.2f}% "
        f"loo_nov={v0_v3.get('oracle_loo_novel_mean',0)*100:.2f}% | "
        f"cov={v0_v3.get('by_modality_pkt_mean',{}).get('covalent',0)*100:.2f}% "
        f"multi={v0_v3.get('by_modality_pkt_mean',{}).get('multi_ligand',0)*100:.2f}% | "
        f"val128 pkt={v0_128['mean']['pocket_recovery']*100:.2f}% chn={v0_128['mean']['chain_recovery']*100:.2f}%",
        flush=True,
    )

    curve_v3 = [{"step": 0, "phase": "init_stage1", **v0_v3}]
    curve_128 = [{"step": 0, "phase": "init_stage1", **v0_128}]
    best_nov = v0_v3.get("novel_fam_pkt_mean", 0.0)
    best_ov = v0_v3["mean"]["pocket_recovery"]
    start_step = 0

    resume_path = out_dir / "resume.pt"
    if args.resume and resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        adapter.load_state_dict(ck["adapter"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        best_nov = float(ck.get("best_nov", best_nov))
        best_ov = float(ck.get("best_ov", best_ov))
        curve_v3 = ck.get("curve_v3", curve_v3)
        curve_128 = ck.get("curve_128", curve_128)
        print(f"Resumed cleanly from step {start_step}", flush=True)

    # 75:25 enzyme:general quota (15 enz, 5 gen per 20 samples)
    quota_pattern = [True] * 15 + [False] * 5
    q_ptr = start_step * args.batch_size
    ce_buf, kl_buf = [], []
    t_log = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard(78, 68)
        in_phase2b = step > args.phase2a_steps
        model.train()
        model.ligandmpnn.eval()
        adapter.train()

        optimizer.zero_grad(set_to_none=True)
        step_ce, step_kl = 0.0, 0.0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, ctx48, mask, native, valid, meta = fetch_pool_item_48(enz_pool, idx, jitter_sigma=jitter, generator=gen)
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
            else:
                idx = deck_gen.next()
                feat, ctx48, mask, native, valid, meta = fetch_pool_item_48(gen_pool, idx, jitter_sigma=0.0, generator=gen)
                sw = 1.0

            with torch.no_grad():
                st = model.encode_static(feat)
            enc = encode_stage2(model, adapter, st, feat["X"], ctx48)
            loss, c_val, k_val = compute_stage2_loss(
                model, ref_model, st, enc, mask, native, valid,
                is_enzyme=is_enz,
                pocket_weight=args.pocket_weight,
                kl_weight=args.kl_weight,
                remask_prob=args.remask_prob,
                generator=gen,
            )
            (loss * sw / args.batch_size).backward()
            step_ce += c_val / args.batch_size
            step_kl += k_val / args.batch_size

        if args.smoke and step == 1:
            ad_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in ad_params if p.grad is not None))
            dec_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in dec_params if p.grad is not None))
            assert ad_gn > 0.0 and dec_gn > 0.0, f"Zero grad detected! ad={ad_gn} dec={dec_gn}"
            print(f"[SMOKE GRAD CHECK OK] ad_gn={ad_gn:.5f} dec_gn={dec_gn:.5f} VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

        torch.nn.utils.clip_grad_norm_(ad_params + dec_params, 1.0)
        optimizer.step()
        scheduler.step()
        ce_buf.append(step_ce)
        kl_buf.append(step_kl)

        if step == 1 or step % 1000 == 0 or step == args.phase2a_steps or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(ce_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            g_abs = float(adapter.gate.detach().abs().mean().item())
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[step {step:5d}/{args.steps} {phase_tag}] ce={mean(ce_buf):.4f} kl_ns={mean(kl_buf):.4f} "
                f"gate={g_abs:.4f} lr_ad={optimizer.param_groups[0]['lr']:.2e} lr_dec={optimizer.param_groups[1]['lr']:.2e} "
                f"speed={rate:.2f} it/s RSS={read_rss_gb():.1f}GB VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB "
                f"T={gpu2_temp_c()}C ETA={eta_h:.2f}h",
                flush=True,
            )
            ce_buf.clear()
            kl_buf.clear()
            t_log = time.monotonic()

        if step % args.resume_every == 0:
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save({
                "step": step,
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_nov": best_nov,
                "best_ov": best_ov,
                "curve_v3": curve_v3,
                "curve_128": curve_128,
            }, tmp)
            tmp.replace(resume_path)

        if step == args.phase2a_steps:
            torch.save(
                {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}},
                out_dir / f"stage2_phase2a_{step}.pt",
            )

        if step % args.val_every == 0 or step == args.steps:
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            rv3 = eval_panel_s2(model, adapter, valv3_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
            r128 = eval_panel_s2(model, adapter, val128_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
            curve_v3.append({"step": step, "phase": phase_tag, **rv3})
            curve_128.append({"step": step, "phase": phase_tag, **r128})
            (out_dir / "val_v3_curve.json").write_text(json.dumps(curve_v3, indent=2) + "\n", encoding="utf-8")
            (out_dir / "val128_curve.json").write_text(json.dumps(curve_128, indent=2) + "\n", encoding="utf-8")

            nv_p = rv3.get("novel_fam_pkt_mean", 0.0)
            ov_p = rv3["mean"]["pocket_recovery"]
            print(
                f"  >>> [VAL step={step:5d} {phase_tag}] val_v3 pkt={ov_p*100:.2f}% "
                f"in={rv3.get('in_family_pkt_mean',0)*100:.2f}% nov={nv_p*100:.2f}% (d={(nv_p-v0_v3.get('novel_fam_pkt_mean',0))*100:+.2f}) "
                f"chn={rv3['mean']['chain_recovery']*100:.2f}% loo={rv3.get('oracle_loo_mean',0)*100:.2f}% "
                f"loo_nov={rv3.get('oracle_loo_novel_mean',0)*100:.2f}% | "
                f"cov={rv3.get('by_modality_pkt_mean',{}).get('covalent',0)*100:.2f}% "
                f"multi={rv3.get('by_modality_pkt_mean',{}).get('multi_ligand',0)*100:.2f}% | "
                f"val128 pkt={r128['mean']['pocket_recovery']*100:.2f}% chn={r128['mean']['chain_recovery']*100:.2f}% gate={rv3['gate_abs_mean']:.4f}",
                flush=True,
            )
            if nv_p > best_nov:
                best_nov = nv_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "stage2_best_valv3_novel.pt")
            if ov_p > best_ov:
                best_ov = ov_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "stage2_best_valv3_overall.pt")

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    assert enc_unchanged, "Official LigandMPNN encoder changed unexpectedly!"
    last_path = out_dir / "stage2_last.pt"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, last_path)

    if args.smoke:
        print(f"=== STAGE 2 SMOKE TEST PASSED CLEANLY (encoder_bitwise_unchanged={enc_unchanged}) ===", flush=True)
        return

    # Free ref_model before calibration & ESMFold
    del ref_model
    torch.cuda.empty_cache()

    print("\n=== Post-Training Step 1: Expanded Dual-Mode Calibration on val128 ===", flush=True)
    calib = calibrate_dual_mode_s2(model, adapter, val128_pre)
    (out_dir / "stage2_calibration.json").write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")

    print("\n=== Post-Training Step 2: EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) ===", flush=True)
    sel_3p1 = calib["mode_3p1"]["selected"]
    sel_8p2 = calib["mode_8p2"]["selected"]
    dev_3p1 = evaluate_enzbench_dev_s2(model, adapter, inside=sel_3p1["inside"], outside=sel_3p1["outside"], rounds=3, refine=1, sb=0.0)
    dev_8p2 = evaluate_enzbench_dev_s2(model, adapter, inside=sel_8p2["inside"], outside=sel_8p2["outside"], rounds=8, refine=2, sb=-0.15)
    for tag, r in [("3+1", dev_3p1), ("8+2", dev_8p2)]:
        e81, p12, n60 = r["enzyme_dev_all81"], r["enzyme_dev_post_lmpnn_12"], r["nonenzyme_60"]
        cov = r["by_modality"].get("covalent", {}).get("mean", {}).get("pocket_recovery", 0.0)
        ml = r["by_modality"].get("multi_ligand", {}).get("mean", {}).get("pocket_recovery", 0.0)
        ec1 = r["by_ec1"].get("1", {}).get("mean", {}).get("pocket_recovery", 0.0)
        print(
            f"  Stage2 [{tag}] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
            f"chn={e81['mean']['chain_recovery']*100:.2f}% | post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
            f"| cov={cov*100:.2f}% multi={ml*100:.2f}% EC1={ec1*100:.2f}% | nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}% "
            f"| {r['timing_ms_mean']} ms ({r['speedup_vs_ar_985_82ms']}x)",
            flush=True,
        )

    esm_res = evaluate_esmfold_109_s2(model, adapter, val128_cases, val128_keys, val128_ctx48, out_dir, inside=sel_8p2["inside"], outside=sel_8p2["outside"], rounds=8, refine=2, sb=-0.15)

    final_report = {
        "stage": "V3_Stage2_Enzyme_Specialization",
        "init_stage1_sha256": EXPECTED_STAGE1_SHA,
        "encoder_bitwise_unchanged": enc_unchanged,
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "calibration": {"mode_3p1": sel_3p1, "mode_8p2": sel_8p2},
        "enzbench_dev": {"mode_3p1": dev_3p1, "mode_8p2": dev_8p2},
        "esmfold_109": esm_res,
    }
    (out_dir / "stage2_final_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STAGE 2 COMPLETE ({final_report['elapsed_hours']} h) -> {out_dir / 'stage2_final_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
