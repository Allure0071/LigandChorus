#!/usr/bin/env python3
"""Formal Stage 1 Training: LigandChorus-V3-Stage1-Base (100% Pure Clean Plan A 48,485, ZERO Enzymes).

Architecture & Training Protocol:
  - Encoder: 100% BITWISE FROZEN official LigandMPNN (ligandmpnn_v_32_010_25.pt, native ctx=25).
  - Decoder: Expanded 192d 6-layer Clean-Residual + Zero-Init Gated EdgeUpdate parallel decoder (~3.9M params).
  - Data: 100% planA_general_clean_48485 (ZERO enzyme data — cleanly separates Stage 1 general parallel
    foundation from Stage 2 enzyme specialization!). 6.0 GB LRU static encoder cache in CPU RAM.
  - Objective: 60% high-context-biased scaffold-first masked CE (50% U(0,1) + 50% U(0.30,0.95)) +
    40% self-conditioned remask correction (directly aligned to 8+2 high-precision iterative decoding!).
  - Schedule: 125,000 steps (batch_size=4, ~10.3 epochs), AdamW(1.5e-4, wd=0.01), warmup 1,000 -> Cosine 1.5e-5.
  - Thermal guard: GPU 2 78C pause / 68C resume. Atomic resume.pt every 5,000 steps.
  - Auto-Evaluation after 125k steps:
      1) Dual-mode diversity-matched calibration on val128 (3+1 sb=0 AND 8+2 sb=-0.15)
      2) Full EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz + RTX 5090 timings)
      3) Full 109-enzyme ESMFold refolding (<=550 aa, fold-k=2, seed=1000) for locked Stage-1 Base (8+2)!
  - Strictly NEVER touches sealed EnzBench-Blind (65 post-2025-08 families)!
"""

import argparse
from collections import OrderedDict, defaultdict
import hashlib
import importlib.util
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
from transformers import AutoTokenizer, EsmForProteinFolding

THIS_DIR = Path(__file__).resolve().parent
REPO_V23 = Path("/data_raid2/lyzhao/projects/LigandChorus")
WORK_REPO = Path("/data_raid2/yxhuang/work_r1r2_repo")
PEER = REPO_V23 / "reproduction/2026-11-27"
sys.path[:0] = [str(THIS_DIR), str(REPO_V23), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.eval_esmfold_refold import (
    aggregate_report,
    fold_sequence,
    score_fold_vs_native,
)
from reproduction.v2_enzyme.train_v23 import MmapPool, vectorized_feature_dict
from v3_stage1_model import build_v3_stage1_model


def tokens_to_sequence(tok_arr) -> str:
    return "".join(AA[int(x)] if 0 <= int(x) < 20 else "X" for x in tok_arr)

DEVICE = torch.device("cuda:0")  # CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2

ENCODER_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
EXPECTED_ENC_SHA = "161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970"
GEN_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/planA_general_clean_48485")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")
PLANA_DIR = Path("/data_raid2/yxhuang/data_10666/planA")
SHARD_ROOT = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards")
ENZBENCH_DIR = Path("/data_raid2/lyzhao/enzbench_dev_v3")
ESMFOLD_DIR = Path("/data_raid2/lyzhao/rl_scorers/esmfold_v1")
PREV_ESMFOLD_AR_V23 = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204/esmfold_109_v23_ar_e18/esmfold_109_v23_ar_e18.per_case.jsonl")
PREV_ESMFOLD_8P2W = Path("/data_raid2/yxhuang/v3_stage_diag_20261204/exp0b_8p2_warm_verify/esmfold_109_8p2_warm.per_case.jsonl")

# Official LigandMPNN reference diversities on val128 (T=0.10)
AR_REF_PKT_DIV = 0.1655
AR_REF_CHN_DIV = 0.2036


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


def read_rss_gb() -> float:
    p = Path("/proc/self/status")
    if p.is_file():
        for ln in p.read_text().splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / (1024 * 1024)
    return 0.0


def tensor_nbytes(t) -> int:
    return t.numel() * t.element_size() if torch.is_tensor(t) else 0


class StaticEncoderLRU:
    """CPU RAM LRU cache for frozen 128d LigandMPNN static encodings (strictly capped at max_gb)."""

    def __init__(self, max_gb: float = 6.0):
        self.max_bytes = int(max_gb * (1024 ** 3))
        self.cur_bytes = 0
        self.store = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: int):
        item = self.store.get(key)
        if item is not None:
            self.store.move_to_end(key)
            self.hits += 1
            return item
        self.misses += 1
        return None

    def put(self, key: int, value):
        nb = sum(tensor_nbytes(x) for x in value[0]) + sum(tensor_nbytes(x) for x in value[1:])
        if nb > self.max_bytes // 4:
            return
        while self.cur_bytes + nb > self.max_bytes and self.store:
            _, (old_val, old_nb) = self.store.popitem(last=False)
            self.cur_bytes -= old_nb
        self.store[key] = (value, nb)
        self.cur_bytes += nb


def fetch_general_item(pool: MmapPool, idx: int, model, cache: StaticEncoderLRU):
    """Fetch (static_enc, mask, S, valid) for Clean Plan A index with LRU caching."""
    hit = cache.get(idx)
    if hit is not None:
        (st_cpu, mask_cpu, s_cpu, valid_cpu), _ = hit
        st = tuple(x.to(DEVICE, non_blocking=True) for x in st_cpu)
        return st, mask_cpu.to(DEVICE, non_blocking=True), s_cpu.to(DEVICE, non_blocking=True), valid_cpu.to(DEVICE, non_blocking=True)

    raw_i = pool.indices[idx]
    r0, a0 = int(pool.offsets[raw_i, 0]), int(pool.offsets[raw_i, 1])
    r1, a1 = int(pool.offsets[raw_i + 1, 0]), int(pool.offsets[raw_i + 1, 1])

    X = torch.from_numpy(np.array(pool.X[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    S = torch.from_numpy(np.array(pool.S[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.long)
    rm = torch.from_numpy(np.array(pool.rm[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    cl = torch.from_numpy(np.array(pool.cl[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.long)
    lm = torch.from_numpy(np.array(pool.lm[r0:r1], copy=True)).to(device=DEVICE, dtype=torch.bool).unsqueeze(0)
    Y = torch.from_numpy(np.array(pool.Y[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.float32)
    Yt = torch.from_numpy(np.array(pool.Yt[a0:a1], copy=True)).to(device=DEVICE, dtype=torch.long)

    if Y.shape[0] > 0:
        feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=25)
    else:
        feat = vectorized_feature_dict(
            X, S,
            torch.zeros(1, 3, device=DEVICE), torch.zeros(1, device=DEVICE, dtype=torch.long),
            rm, cl, num_ligand_atoms=25,
        )
        feat["Y_m"].zero_()

    st = model.encode_static(feat)
    mask = feat["mask"]
    native = feat["S"]
    valid = mask.bool() & lm & (native >= 0) & (native < 20)
    if not bool(valid.any()):
        valid = mask.bool() & (native >= 0) & (native < 20)

    # Store compact fp16 h_V/h_E in CPU LRU to double cache capacity (~40k+ structures cached in 6 GB!)
    st_cpu = (
        st[0].detach().to(dtype=torch.float16).cpu(),
        st[1].detach().to(dtype=torch.float16).cpu(),
        st[2].detach().cpu(),
        st[3].detach().to(dtype=torch.float16).cpu(),
        st[4].detach().cpu(),
    )
    cache.put(idx, (st_cpu, mask.detach().cpu(), native.detach().cpu(), valid.detach().cpu()))
    return st, mask, native, valid


def compute_stage1_loss(model, encoded, mask, native, valid, *, remask_prob: float, generator: torch.Generator):
    """60% high-context-biased scaffold-first masked CE + 40% self-conditioned remask polish."""
    shell = encoded[4]
    do_remask = float(torch.rand((), device=DEVICE, generator=generator).item()) < remask_prob

    if not do_remask:
        # 50% full U(0,1) + 50% dense-context U(0.30, 0.95) aligned to 8+2 iterative unmasking!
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
        return F.cross_entropy(logits[masked], native[masked]), "mask"

    # Self-conditioned remask correction branch (dense-context sidechain clash resolution!)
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
    bw = torch.where(to_remask[valid], 1.0, 0.3)
    return (ce_all * bw).sum() / bw.sum().clamp_min(1e-6), "remask"


def load_val128_cases(smoke: bool = False):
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
    return cases, val_keys


def load_val_v3_cases(smoke: bool = False):
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    if smoke:
        in_r = [r for r in rows if r.get("val_subset") == "val_v3_in_family"][:3]
        nv_r = [r for r in rows if r.get("val_subset") == "val_v3_novel_fam"][:3]
        rows = in_r + nv_r
    out = []
    for r in rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, "cpu", num_ligand_atoms=25)
        native = feat["S"]
        tcl = r["target_chain_labels"]
        sm = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long)) & (native >= 0) & (native < 20)
        pos = [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(sm[0, int(p)])]
        out.append({"key": r["key"], "subset": r["val_subset"], "feat": feat, "score_mask": sm[0], "pocket_p": torch.tensor(pos, dtype=torch.long)})
    return out


@torch.inference_mode()
def precompute_val_static(model, cases_list, is_val128: bool):
    """Precompute frozen 128d static encoder outputs once for fast validation."""
    out = []
    for c in cases_list:
        feat = c.features if is_val128 else c["feat"]
        f_gpu = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in feat.items()}
        st = model.encode_static(f_gpu)
        st_cpu = tuple(x.detach().cpu() for x in st)
        out.append({
            "st": st_cpu,
            "mask": feat["mask"],
            "design": feat["mask"].bool() & feat["chain_mask"].bool(),
            "native": feat["S"],
            "chain_m": c.chain_mask[0] if is_val128 else c["score_mask"],
            "pocket_p": c.pocket_positions if is_val128 else c["pocket_p"],
            "subset": "val128" if is_val128 else c["subset"],
        })
    return out


@torch.inference_mode()
def eval_panel(model, precomp, *, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0, with_loo=True):
    model.eval()
    pairs = torch.triu_indices(10, 10, offset=1, device=DEVICE)
    rows = []
    loo_all = []
    if with_loo:
        torch.cuda.empty_cache()
    for idx, item in enumerate(precomp):
        st = tuple(x.to(DEVICE) for x in item["st"])
        enc = model.apply_vcb(st)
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
        rows.append({**m, "subset": item["subset"]})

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
            loo_all.append(float((torch.cat(chunks, dim=0) == native[0, pocket_p]).float().mean().item()))

    ks = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    res = {
        "n": len(rows),
        "mean": {k: round(mean(r[k] for r in rows), 5) for k in ks},
        "median": {k: round(median(r[k] for r in rows), 5) for k in ks},
    }
    if with_loo and loo_all:
        res["oracle_loo_mean"] = round(mean(loo_all), 5)
    nov = [r for r in rows if r["subset"] == "val_v3_novel_fam"]
    if nov:
        res["novel_fam_pkt_mean"] = round(mean(r["pocket_recovery"] for r in nov), 5)
    return res


@torch.inference_mode()
def calibrate_dual_mode(model, val128_pre):
    """Calibrate diversity-matched (T_in, T_out) on val128 for BOTH 3+1 (sb=0) and 8+2 (sb=-0.15)."""
    out = {}
    for mode_name, rounds, refine, sb in [("mode_3p1", 3, 1, 0.0), ("mode_8p2", 8, 2, -0.15)]:
        t_ins = [0.24, 0.26, 0.28, 0.30, 0.32]
        t_outs = [0.38, 0.41, 0.44, 0.47, 0.50]
        cands = []
        for ti in t_ins:
            for to in t_outs:
                r = eval_panel(model, val128_pre, inside=ti, outside=to, rounds=rounds, refine=refine, sb=sb, with_loo=False)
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
def evaluate_enzbench_dev(model, *, inside, outside, rounds, refine, sb):
    model.eval()
    panel = [json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_panel.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = {r["key"]: r for r in (json.loads(l) for l in (ENZBENCH_DIR / "enzbench_dev_v3_references.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    pairs = np.triu_indices(10, k=1)

    # Warmup
    w_rec = load_record(Path(panel[0]["e18_input_path"]))
    w_feat = structure_to_feature_dict(w_rec, DEVICE, num_ligand_atoms=25)
    w_enc = model.encode(w_feat)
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
        ch_idx = (feat["chain_labels"][0] == cl).nonzero().flatten()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = model.encode(feat)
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


def evaluate_esmfold_109(model, val128_cases, val128_keys, out_dir: Path, *, inside, outside, rounds=8, refine=2, sb=-0.15):
    print(f"\n=== 109-Enzyme ESMFold for Stage-1 Base (8+2, T={inside}/{outside}, sb={sb}) ===", flush=True)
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
        case_bank.append({"orig_idx": i, "key": val128_keys[i], "length": L, "wt_seq": tokens_to_sequence(wt_tok), "native_ca": native_ca, "local_pocket": local_pocket, "pos_idx": pos_idx, "case": case, "seqs": []})

    model.eval()
    with torch.inference_mode():
        for rec in case_bank:
            feat = {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in rec["case"].features.items()}
            enc = model.encode(feat)
            design = feat["mask"].bool() & feat["chain_mask"].bool()
            tok = model.sample_v2(enc, feat["mask"], design, samples=10, inside=inside, outside=outside, rounds=rounds, refine_rounds=refine, remask_frac=0.20, shell_bonus=sb, seed=1000 + rec["orig_idx"])
            sub = tok[:2, rec["pos_idx"].to(DEVICE)].cpu().numpy()
            rec["seqs"] = [tokens_to_sequence(row) for row in sub]
    for r in case_bank:
        r.pop("case", None)
        r.pop("pos_idx", None)

    model.cpu()
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(ESMFOLD_DIR), local_files_only=True)
    esmfold = EsmForProteinFolding.from_pretrained(str(ESMFOLD_DIR), local_files_only=True, low_cpu_mem_usage=True)
    esmfold.esm = esmfold.esm.half()
    esmfold.trunk.set_chunk_size(64)
    esmfold = esmfold.to(DEVICE).eval()

    jsonl_path = out_dir / "esmfold_109_stage1_8p2.per_case.jsonl"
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
                "models": {"v3_stage1_base_8p2": {"samples": cand_scores, "mean": {k: float(mean(c[k] for c in cand_scores)) for k in m_keys}}},
            }
            fout.write(json.dumps(out_row) + "\n")
            fout.flush()
            done_by_key[rec["key"]] = out_row
            if idx_p == 1 or idx_p % 20 == 0 or idx_p == len(case_bank):
                m = out_row["models"]["v3_stage1_base_8p2"]["mean"]
                print(f"  [ESMFold {idx_p}/{len(case_bank)}] {rec['key']} scTM={m['scTM']:.3f} scRMSD={m['scRMSD']:.2f} T={gpu2_temp_c()}C", flush=True)

    prev_map = defaultdict(dict)
    for src in (PREV_ESMFOLD_AR_V23, PREV_ESMFOLD_8P2W):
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

    order = [m for m in ["v2_3_200k", "v2_3_8p2_sbm15_warm", "v3_stage1_base_8p2", "official_ligandmpnn_ar"] if m in merged[0]["models"]]
    summary = aggregate_report(merged, order, "official_ligandmpnn_ar")
    for m in order:
        s = summary[m]
        print(
            f"  {m:24s} | scTM={s['scTM']['mean']:.4f} scRMSD={s['scRMSD']['mean']:.3f} "
            f"pLDDT={s['pLDDT']['mean']:.2f} scRMSD<=2A={s['pass_scRMSD_2A']['mean']*100:.2f}% "
            f"pkt<=2A={s['pass_pocket_2A']['mean']*100:.2f}% strict={s['pass_all_strict']['mean']*100:.2f}%",
            flush=True,
        )
    return {"n_enzymes": len(merged), "order": order, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage1_general_base_192d6L"))
    ap.add_argument("--steps", type=int, default=125000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--decoder-layers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--remask-prob", type=float, default=0.40)
    ap.add_argument("--val-every", type=int, default=10000)
    ap.add_argument("--resume-every", type=int, default=5000)
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 8
        args.warmup = 2
        args.val_every = 4
        args.resume_every = 4

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(ENCODER_WEIGHTS) == EXPECTED_ENC_SHA, "Official LigandMPNN encoder SHA mismatch!"

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    t0 = time.monotonic()

    gen_pool = MmapPool(GEN_MMAP, limit=16 if args.smoke else 0)
    model = build_v3_stage1_model(
        DEVICE, ENCODER_WEIGHTS,
        enc_dim=128,
        hidden_dim=args.hidden_dim,
        num_decoder_layers=args.decoder_layers,
        use_vcb=True,
        use_edge_update=True,
        decoder_dropout=0.0,
    )
    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}
    dec_params = list(model.decoder_parameters())
    n_dec = sum(p.numel() for p in dec_params)

    proto = {
        "stage": "V3_Stage1_General_Parallel_Base",
        "dataset": "100% planA_general_clean_48485 (ZERO enzyme data)",
        "encoder_weights": str(ENCODER_WEIGHTS),
        "encoder_sha256": EXPECTED_ENC_SHA,
        "encoder_frozen": True,
        "enc_dim": 128,
        "hidden_dim": args.hidden_dim,
        "decoder_layers": args.decoder_layers,
        "use_vcb": True,
        "use_edge_update": True,
        "clean_residual": True,
        "decoder_dropout": 0.0,
        "shell_cb_cutoff": 6.5,
        "shell_cos_min": -0.1,
        "shell_ca_cutoff": 5.0,
        "trainable_params": n_dec,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "warmup": args.warmup,
        "remask_prob": args.remask_prob,
        "seed": args.seed,
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(f"=== Stage 1 General Parallel Base | pool={len(gen_pool)} (0 enzymes) | hidden={args.hidden_dim} x {args.decoder_layers}L | trainable={n_dec:,} ===", flush=True)

    optimizer = torch.optim.AdamW(dec_params, lr=args.lr, weight_decay=0.01)

    def lr_fn(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(args.warmup, 1))
        prog = min(max((step - args.warmup) / max(args.steps - args.warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    cache = StaticEncoderLRU(max_gb=args.cache_gb)

    val128_cases, val128_keys = load_val128_cases(smoke=args.smoke)
    valv3_cases = load_val_v3_cases(smoke=args.smoke)
    val128_pre = precompute_val_static(model, val128_cases, is_val128=True)
    valv3_pre = precompute_val_static(model, valv3_cases, is_val128=False)
    print(f"Precomputed validation static features: val128={len(val128_pre)}, val_v3={len(valv3_pre)} | RSS={read_rss_gb():.2f} GB", flush=True)

    # Deterministic epoch-shuffled general pool sampler (sampling without replacement per epoch!)
    rng_np = np.random.default_rng(args.seed)
    perm_buf = []

    def next_gen_idx() -> int:
        if not perm_buf:
            perm_buf.extend(rng_np.permutation(len(gen_pool)).tolist())
        return int(perm_buf.pop())

    start_step = 0
    best_v128 = -1.0
    best_vv3 = -1.0
    curve_v128, curve_vv3 = [], []
    resume_path = out_dir / "resume.pt"
    if args.resume and resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        best_v128 = float(ck.get("best_v128", -1.0))
        best_vv3 = float(ck.get("best_vv3", -1.0))
        curve_v128 = ck.get("curve_v128", [])
        curve_vv3 = ck.get("curve_vv3", [])
        print(f"Resumed cleanly from step {start_step}", flush=True)

    milestones = {25000, 50000, 75000, 100000, args.steps}
    loss_buf = []
    t_log = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard(78, 68)
        model.train()
        model.ligandmpnn.eval()

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.batch_size):
            idx = next_gen_idx()
            st, mask, native, valid = fetch_general_item(gen_pool, idx, model, cache)
            # Cast fp16 cached static tensors back to fp32 for clean FP32 decoder math
            st_f32 = (st[0].float(), st[1].float(), st[2], st[3].float(), st[4])
            enc = model.apply_vcb(st_f32)
            loss, _ = compute_stage1_loss(model, enc, mask, native, valid, remask_prob=args.remask_prob, generator=gen)
            (loss / args.batch_size).backward()
            step_loss += float(loss.item()) / args.batch_size

        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        optimizer.step()
        scheduler.step()
        loss_buf.append(step_loss)

        if step == 1 or step % 2000 == 0 or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(loss_buf) / dt
            hit_rate = 100.0 * cache.hits / max(cache.hits + cache.misses, 1)
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[step {step:6d}/{args.steps}] ce={mean(loss_buf):.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"speed={rate:.2f} it/s cache_hit={hit_rate:4.1f}% ({cache.cur_bytes/1e9:.2f}GB) "
                f"RSS={read_rss_gb():.1f}GB VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB T={gpu2_temp_c()}C ETA={eta_h:.2f}h",
                flush=True,
            )
            loss_buf.clear()
            t_log = time.monotonic()

        if step % args.resume_every == 0:
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save({
                "step": step,
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_v128": best_v128,
                "best_vv3": best_vv3,
                "curve_v128": curve_v128,
                "curve_vv3": curve_vv3,
            }, tmp)
            tmp.replace(resume_path)

        if step in milestones:
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / f"stage1_step{step}.pt")

        if step % args.val_every == 0 or step == args.steps:
            # Monitor at fixed T=0.28/0.43 for both 3+1 and 8+2 (and 1-shot gap check!)
            r128_3p1 = eval_panel(model, val128_pre, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0, with_loo=True)
            r128_8p2 = eval_panel(model, val128_pre, inside=0.28, outside=0.43, rounds=8, refine=2, sb=-0.15, with_loo=False)
            r128_1sh = eval_panel(model, val128_pre, inside=0.28, outside=0.43, rounds=1, refine=0, sb=0.0, with_loo=False)
            rv3_3p1 = eval_panel(model, valv3_pre, inside=0.28, outside=0.43, rounds=3, refine=1, sb=0.0, with_loo=True)

            curve_v128.append({"step": step, "mode_3p1": r128_3p1, "mode_8p2": r128_8p2, "mode_1shot": r128_1sh})
            curve_vv3.append({"step": step, "mode_3p1": rv3_3p1})
            (out_dir / "val128_curve.json").write_text(json.dumps(curve_v128, indent=2) + "\n", encoding="utf-8")
            (out_dir / "valv3_zeroshot_curve.json").write_text(json.dumps(curve_vv3, indent=2) + "\n", encoding="utf-8")

            p128 = r128_3p1["mean"]["pocket_recovery"]
            pv3 = rv3_3p1["mean"]["pocket_recovery"]
            print(
                f"  >>> [VAL step={step:6d}] val128(3+1) pkt={p128*100:.2f}% chn={r128_3p1['mean']['chain_recovery']*100:.2f}% "
                f"loo={r128_3p1['oracle_loo_mean']*100:.2f}% | 1sh={r128_1sh['mean']['pocket_recovery']*100:.2f}% "
                f"8+2={r128_8p2['mean']['pocket_recovery']*100:.2f}% | "
                f"val_v3_0shot pkt={pv3*100:.2f}% nov={rv3_3p1.get('novel_fam_pkt_mean',0)*100:.2f}% chn={rv3_3p1['mean']['chain_recovery']*100:.2f}%",
                flush=True,
            )
            if p128 > best_v128:
                best_v128 = p128
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "stage1_best_val128.pt")
            if pv3 > best_vv3:
                best_vv3 = pv3
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "stage1_best_valv3.pt")

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    assert enc_unchanged, "Official LigandMPNN encoder changed!"
    last_path = out_dir / "stage1_last.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, last_path)

    if args.smoke:
        print(f"=== STAGE 1 SMOKE TEST PASSED CLEANLY (encoder_bitwise_unchanged={enc_unchanged}) ===", flush=True)
        return

    # Auto-Calibration + EnzBench-Dev + 109-Enzyme ESMFold on stage1_last.pt!
    print("\n=== Post-Training Step 1: Dual-Mode Calibration on val128 ===", flush=True)
    calib = calibrate_dual_mode(model, val128_pre)
    (out_dir / "stage1_calibration.json").write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")

    print("\n=== Post-Training Step 2: EnzBench-Dev (81 enz + 12 post-LMPNN + 60 nonenz) ===", flush=True)
    sel_3p1 = calib["mode_3p1"]["selected"]
    sel_8p2 = calib["mode_8p2"]["selected"]
    dev_3p1 = evaluate_enzbench_dev(model, inside=sel_3p1["inside"], outside=sel_3p1["outside"], rounds=3, refine=1, sb=0.0)
    dev_8p2 = evaluate_enzbench_dev(model, inside=sel_8p2["inside"], outside=sel_8p2["outside"], rounds=8, refine=2, sb=-0.15)
    for tag, r in [("3+1", dev_3p1), ("8+2", dev_8p2)]:
        e81, p12, n60 = r["enzyme_dev_all81"], r["enzyme_dev_post_lmpnn_12"], r["nonenzyme_60"]
        print(
            f"  Stage1 [{tag}] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
            f"chn={e81['mean']['chain_recovery']*100:.2f}% | post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
            f"| nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}% | {r['timing_ms_mean']} ms ({r['speedup_vs_ar_985_82ms']}x)",
            flush=True,
        )

    esm_res = evaluate_esmfold_109(model, val128_cases, val128_keys, out_dir, inside=sel_8p2["inside"], outside=sel_8p2["outside"], rounds=8, refine=2, sb=-0.15)

    final_report = {
        "stage": "V3_Stage1_General_Parallel_Base",
        "encoder_bitwise_unchanged": enc_unchanged,
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "calibration": {"mode_3p1": sel_3p1, "mode_8p2": sel_8p2},
        "enzbench_dev": {"mode_3p1": dev_3p1, "mode_8p2": dev_8p2},
        "esmfold_109": esm_res,
    }
    (out_dir / "stage1_final_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STAGE 1 COMPLETE ({final_report['elapsed_hours']} h) -> {out_dir / 'stage1_final_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
