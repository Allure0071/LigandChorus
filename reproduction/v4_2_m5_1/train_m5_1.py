#!/usr/bin/env python3
"""V4.2-M5.1 Post-Training Runner (P0/P1-Hardened, Resumable, Fully Audited).

Runs in the `mlip` isolated environment (PyTorch 2.11+cu128 + esm + transformers).
Implements all P0/P1 fixes from the Dec 20 technical audits:
  - Hard SHA-256 & train_indices.npy whitelist checks (Gate 0 & Gate 1)
  - Mandatory online 4-judge scorer (no silent VespaG-only fallback in formal mode)
  - Zero silent cache skips; strict AA/length/pocket-diff validation
  - Strict pocket-masked QM-DPO (NO fallback to full-chain diff) & strict Pareto fields
  - Without-replacement EpochDeck (Evo) & equal-weight ClusterPairDeck (QM)
  - Separate inference checkpoints (step_XXXX.pt / best.pt / last.pt) & resumable state
  - Independent fixed 20-AA KL(ref || policy) probe + full V4.1-val.1 validation (0.26/0.30)
  - RSS (< 62 GiB) & GPU peak VRAM logging, sampling trace, and pre-registered best selector
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
V42_DIR = REPO_ROOT / "reproduction" / "v4_2"
for _p in (THIS_DIR, V42_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from data_prep import RawEnzymeMmap, REQUIRED_CACHE_KEYS, sha256_file
from ligandchorus.data import MmapPool, extract_48_ligand_context, load_record, structure_to_feature_dict, vectorized_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint, verify_encoder_frozen
from ligandchorus.post_training import (
    GRPOConfig,
    compute_thermompnn_hinge_gates,
    grpo_loss_for_group,
    prepare_policy_for_grpo,
    rank_percentiles,
)
from m5_1_core import (
    AA20_TO_IDX,
    ClusterPairDeck,
    EpochDeck,
    select_best_checkpoint,
    strict_pareto_accepts,
    strict_pocket_qm_dpo_loss,
    validate_pair_record,
    validate_schedule,
)
from v41_validation import load_v41_rows


def _rss_gib() -> float:
    p = Path("/proc/self/status")
    if p.is_file():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / (1024.0 * 1024.0), 3)
    return 0.0


def _load_online_scorer(script_path: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("_online_modeb_scorer_m51", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load OnlineModeBScorer from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OnlineModeBScorer(device)


def _fetch_enzyme_feat(mm: RawEnzymeMmap, raw_idx: int, device: torch.device) -> dict:
    rec = mm.get_numpy_record(raw_idx)
    X = torch.from_numpy(rec["X"]).to(device=device, dtype=torch.float32)
    S = torch.from_numpy(rec["S"]).to(device=device, dtype=torch.long)
    rm = torch.from_numpy(rec["residue_mask"]).to(device=device, dtype=torch.float32)
    cl = torch.from_numpy(rec["chain_labels"]).to(device=device, dtype=torch.long)
    Y = torch.from_numpy(rec["Y"]).to(device=device, dtype=torch.float32)
    Yt = torch.from_numpy(rec["Y_t"]).to(device=device, dtype=torch.long)
    feat = vectorized_feature_dict(X, S, Y, Yt, rm, cl, num_ligand_atoms=25)
    feat["_ctx48"] = extract_48_ligand_context(feat["X"], Y, Yt)
    return feat


def _build_qm_enc_cache(policy, pairs: list[dict], mm: RawEnzymeMmap, device: torch.device) -> tuple[dict, float]:
    t0 = time.monotonic()
    cache = {}
    unique_idx = {}
    for row in pairs:
        k = row["key"]
        ri = int(row["raw_index"])
        if k in unique_idx and unique_idx[k] != ri:
            raise ValueError(f"Conflicting raw_index for QM key {k}: {unique_idx[k]} vs {ri}")
        unique_idx[k] = ri
    with torch.no_grad():
        for k, ri in unique_idx.items():
            feat = _fetch_enzyme_feat(mm, ri, device)
            static_enc = policy.encode_static(feat)
            cache[k] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "X": feat["X"].detach().cpu(),
                "ctx48": tuple(t.detach().cpu() for t in feat["_ctx48"]),
                "mask": feat["mask"].detach().cpu(),
                "valid": (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu(),
            }
    return cache, round(time.monotonic() - t0, 2)


def _prepare_val_items(rows: list[dict], val_source_root: Path, device: torch.device) -> list[dict]:
    items = []
    for i, row in enumerate(rows):
        rec = load_record(val_source_root / row["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        native = feat["S"]
        score_mask = (
            feat["mask"].bool()
            & torch.isin(feat["chain_labels"], torch.tensor(row["target_chain_labels"], device=device, dtype=torch.long))
            & (native >= 0)
            & (native < 20)
        )
        ch_idx = torch.nonzero(score_mask[0], as_tuple=False).flatten().cpu().numpy()
        nat_sub = native[0, ch_idx].cpu().numpy()
        g2l = {int(g): li for li, g in enumerate(ch_idx.tolist())}
        pkt_local = [g2l[int(p)] for p in row["pocket_positions_global"] if int(p) in g2l]
        pkt_global = [int(p) for p in row["pocket_positions_global"] if int(p) in g2l]
        items.append({
            "key": row["key"],
            "subset": row["val_subset"],
            "feat_cpu": {k: (v.detach().cpu() if torch.is_tensor(v) else (tuple(t.detach().cpu() for t in v) if k == "_ctx48" else v)) for k, v in feat.items()},
            "score_mask_cpu": score_mask[0].detach().cpu(),
            "ch_idx": ch_idx,
            "nat_sub": nat_sub,
            "pkt_local": pkt_local,
            "pkt_global": pkt_global,
        })
    return items


def _build_fixed_probe(val_items: list[dict], general_pool: MmapPool, device: torch.device, seed: int) -> list[dict]:
    """Fixed independent masked 20-AA distribution KL probe across val & general replay."""
    rng = random.Random(seed)
    picked_in = [it for it in val_items if it["subset"] == "val_v3_in_family"][:24]
    picked_nov = [it for it in val_items if it["subset"] == "val_v3_novel_fam"][:24]
    probes = []

    def make_entry(feat_cpu, valid_cpu, pkt_global, group):
        S = feat_cpu["S"]
        L = int(S.shape[1])
        gen = torch.Generator().manual_seed(seed + len(probes) * 131)
        keep = valid_cpu & (torch.rand((1, L), generator=gen) < 0.5)
        masked = valid_cpu & (~keep)
        if not bool(masked.any()):
            masked = valid_cpu.clone()
            keep = torch.zeros_like(valid_cpu)
        pkt_mask = torch.zeros((1, L), dtype=torch.bool)
        if pkt_global:
            pkt_mask[0, pkt_global] = True
        probes.append({
            "group": group,
            "feat_cpu": feat_cpu,
            "keep_cpu": keep,
            "masked_cpu": masked,
            "pkt_mask_cpu": pkt_mask & masked,
            "nonpkt_mask_cpu": (~pkt_mask) & masked,
            "valid_cpu": valid_cpu,
        })

    for it in picked_in:
        make_entry(it["feat_cpu"], it["score_mask_cpu"].unsqueeze(0), it["pkt_global"], "in_family")
    for it in picked_nov:
        make_entry(it["feat_cpu"], it["score_mask_cpu"].unsqueeze(0), it["pkt_global"], "novel_family")

    gen_indices = [rng.randrange(len(general_pool)) for _ in range(min(16, len(general_pool)))]
    for gi in gen_indices:
        feat, lm, _ = general_pool.fetch_on_device(gi, torch.device("cpu"), include_ctx48=True)
        valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
        if bool(valid.any()):
            make_entry(feat, valid, [], "general")
    return probes


@torch.inference_mode()
def _eval_kl_probe(policy, ref_policy, probes: list[dict], device: torch.device) -> dict[str, float]:
    policy.eval()
    buckets = {"all": [], "pocket": [], "non_pocket": [], "novel_family": [], "general": []}
    per_obj = []
    for pr in probes:
        feat = {
            k: (v.to(device) if torch.is_tensor(v) else (tuple(t.to(device) for t in v) if k == "_ctx48" else v))
            for k, v in pr["feat_cpu"].items()
        }
        keep = pr["keep_cpu"].to(device)
        masked = pr["masked_cpu"].to(device)
        valid = pr["valid_cpu"].to(device)
        noisy = feat["S"].masked_fill(~keep, policy.mask_token)
        clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
        ref_lp = F.log_softmax(ref_policy.decode(ref_policy.encode(feat), feat["mask"], noisy, clock)[:, :, :20].float(), dim=-1)
        pol_lp = F.log_softmax(policy.decode(policy.encode(feat), feat["mask"], noisy, clock)[:, :, :20].float(), dim=-1)
        kl_pos = (ref_lp.exp() * (ref_lp - pol_lp)).sum(dim=-1)  # [1, L]
        vals = kl_pos[masked]
        if vals.numel() == 0:
            continue
        m_val = float(vals.mean().item())
        per_obj.append(m_val)
        if pr["group"] == "general":
            buckets["general"].append(m_val)
        else:
            buckets["all"].append(m_val)
            if pr["group"] == "novel_family":
                buckets["novel_family"].append(m_val)
            pm = pr["pkt_mask_cpu"].to(device)
            npm = pr["nonpkt_mask_cpu"].to(device)
            if bool(pm.any()):
                buckets["pocket"].append(float(kl_pos[pm].mean().item()))
            if bool(npm.any()):
                buckets["non_pocket"].append(float(kl_pos[npm].mean().item()))

    out = {f"probe_kl_{k}": round(float(np.mean(v)), 6) if v else 0.0 for k, v in buckets.items()}
    out["probe_kl_ref_to_policy"] = out["probe_kl_all"]
    out["probe_kl_p95"] = round(float(np.percentile(per_obj, 95)), 6) if per_obj else 0.0
    return out


@torch.inference_mode()
def _eval_v41_validation(policy, val_items: list[dict], vcfg: dict, device: torch.device) -> dict:
    policy.eval()
    t0 = time.monotonic()
    pr, cr, pd, cd, nov_pr, fam_pr = [], [], [], [], [], []
    inside = float(vcfg["inside"])
    outside = float(vcfg["outside"])
    rounds = int(vcfg["rounds"])
    refine = int(vcfg["refine_rounds"])
    remask = float(vcfg["remask_frac"])
    sb = float(vcfg["shell_bonus"])
    samples = int(vcfg["samples"])
    seed_base = int(vcfg["seed"])

    for i, item in enumerate(val_items):
        feat = {
            k: (v.to(device) if torch.is_tensor(v) else (tuple(t.to(device) for t in v) if k == "_ctx48" else v))
            for k, v in item["feat_cpu"].items()
        }
        enc = policy.encode(feat)
        design = feat["mask"].bool() & feat["chain_mask"].bool()
        tok = policy.sample_v2(
            enc, feat["mask"], design, samples=samples,
            inside=inside, outside=outside, rounds=rounds, refine_rounds=refine,
            remask_frac=remask, shell_bonus=sb, seed=seed_base + i, use_bf16=True,
        )
        sub = tok[:, item["ch_idx"]].detach().cpu().numpy()
        m = sequence_recovery_and_diversity(sub, item["nat_sub"], item["pkt_local"])
        pr.append(m["pocket_recovery"])
        cr.append(m["chain_recovery"])
        pd.append(m["pocket_diversity"])
        cd.append(m["chain_diversity"])
        if item["subset"] == "val_v3_novel_fam":
            nov_pr.append(m["pocket_recovery"])
        else:
            fam_pr.append(m["pocket_recovery"])

    return {
        "n_val": len(val_items),
        "pkt_rec": round(statistics.mean(pr) * 100.0, 2),
        "in_family_pkt_rec": round(statistics.mean(fam_pr) * 100.0, 2) if fam_pr else 0.0,
        "nov_pkt_rec": round(statistics.mean(nov_pr) * 100.0, 2) if nov_pr else 0.0,
        "chn_rec": round(statistics.mean(cr) * 100.0, 2),
        "pkt_div": round(statistics.mean(pd) * 100.0, 2),
        "chn_div": round(statistics.mean(cd) * 100.0, 2),
        "val_elapsed_s": round(time.monotonic() - t0, 1),
    }


def _general_sft_step(policy, general_pool: MmapPool, device: torch.device, rng: random.Random, gen: torch.Generator, label_smoothing: float):
    idx = rng.randrange(len(general_pool))
    feat, lm, _ = general_pool.fetch_on_device(idx, device, include_ctx48=True)
    valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
    if not bool(valid.any()):
        return None, idx
    with torch.no_grad():
        static_enc = policy.encode_static(feat)
    t_frac = 0.85 * float(torch.rand((), device=device, generator=gen).item())
    keep = valid & (torch.rand(valid.shape, device=device, generator=gen) < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None, idx
    noisy = feat["S"].masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
    enc = policy.encode_from_static(static_enc, feat["X"], feat["_ctx48"])
    logits = policy.decode(enc, feat["mask"], noisy, clock)[:, :, :20].float()
    return F.cross_entropy(logits[masked], feat["S"][masked], label_smoothing=label_smoothing), idx


def _write_val_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = [
        "step", "updates", "n_val", "pkt_rec", "in_family_pkt_rec", "nov_pkt_rec",
        "chn_rec", "pkt_div", "chn_div", "probe_kl_ref_to_policy", "probe_kl_pocket",
        "probe_kl_non_pocket", "probe_kl_novel_family", "probe_kl_general", "probe_kl_p95",
        "encoder_frozen", "val_elapsed_s", "guardrail_ok", "reject_reasons",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = dict(r)
            if isinstance(out.get("reject_reasons"), list):
                out["reject_reasons"] = ";".join(out["reject_reasons"])
            w.writerow(out)


def _save_resume_state(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "v4_2_m5_1.json")
    ap.add_argument("--run-profile", choices=["baseline_800", "main_2064"], default="main_2064")
    ap.add_argument("--stage2-ckpt", type=Path, required=True)
    ap.add_argument("--encoder-weights", type=Path, required=True)
    ap.add_argument("--enzyme-mmap", type=Path, required=True)
    ap.add_argument("--train-indices", type=Path, required=True)
    ap.add_argument("--general-mmap", type=Path, required=True)
    ap.add_argument("--evo-pool", type=Path, required=True)
    ap.add_argument("--evo-cache-dir", type=Path, required=True)
    ap.add_argument("--pairs-file", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, required=True)
    ap.add_argument("--detail-metadata", type=Path, required=True)
    ap.add_argument("--val-source-root", type=Path, required=True)
    ap.add_argument("--online-scorer-script", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr-adapter", type=float, default=None)
    ap.add_argument("--lr-decoder", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-steps", type=str, default=None, help="Comma-separated step milestones")
    ap.add_argument("--val-steps", type=str, default=None, help="Comma-separated val milestones")
    ap.add_argument("--val-limit", type=int, default=0, help="Only for fast smoke; 0 = full 343")
    ap.add_argument("--skip-val", action="store_true", help="Only for fast smoke tests")
    ap.add_argument("--save-resume-at", type=int, default=0, help="Optional checkpoint step to write resume_state.pt")
    ap.add_argument("--resume", type=Path, default=None, help="Resume from saved resume_state.pt")
    ap.add_argument("--k800-probe-kl", type=float, default=None, help="Reference KL from independent 800-step baseline")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="Allow reduced smoke step/accum/limit checks")
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    fp = cfg["fingerprints"]
    rcfg = cfg["runs"][args.run_profile]
    gcfg = cfg["grpo"]
    ecfg = cfg["evo_rewards"]
    dcfg = cfg["qm_dpo"]
    vcfg = cfg["validation"]

    total_steps = int(args.total_steps if args.total_steps is not None else rcfg["total_steps"])
    grad_accum = int(args.grad_accum if args.grad_accum is not None else rcfg["grad_accum"])
    interleave_every = int(dcfg["interleave_every"])
    planned_updates = validate_schedule(total_steps, grad_accum, interleave_every)

    lr_adapter = float(args.lr_adapter if args.lr_adapter is not None else rcfg["lr_adapter"])
    lr_decoder = float(args.lr_decoder if args.lr_decoder is not None else rcfg["lr_decoder"])
    seed = int(args.seed if args.seed is not None else rcfg["seed"])
    save_steps = sorted({int(x) for x in args.save_steps.split(",") if x.strip()}) if args.save_steps else list(rcfg["save_steps"])
    val_steps = sorted({int(x) for x in args.val_steps.split(",") if x.strip()}) if args.val_steps else list(rcfg["val_steps"])
    for ms in set(save_steps) | set(val_steps):
        if ms != 0 and ms % grad_accum != 0:
            raise ValueError(f"Milestone step {ms} is not aligned with grad_accum={grad_accum}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Gate 0: Verify starting checkpoint SHA-256 and train_indices whitelist
    init_sha = sha256_file(args.stage2_ckpt)
    if init_sha != fp["init_stage2_sha256"]:
        raise RuntimeError(f"Init stage2 SHA mismatch: {init_sha} != {fp['init_stage2_sha256']}")
    train_idx_sha = sha256_file(args.train_indices)
    if train_idx_sha != fp["train_indices_sha256"]:
        raise RuntimeError(f"train_indices SHA mismatch: {train_idx_sha}")
    train_idx_set = set(np.load(args.train_indices).tolist())

    # Gate 1/2: Load and strictly verify Evo pool & 100% cache completeness (ZERO silent skips)
    evo_rows = [json.loads(ln) for ln in args.evo_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in evo_rows:
        if int(r["raw_index"]) not in train_idx_set:
            raise RuntimeError(f"Evo key {r['key']} raw_index {r['raw_index']} not in train_indices.npy!")
        cp = args.evo_cache_dir / f"{r['key']}.npz"
        if not cp.is_file():
            raise FileNotFoundError(f"Missing evo cache for {r['key']}: {cp}")
        with np.load(cp) as z:
            miss = set(REQUIRED_CACHE_KEYS) - set(z.files)
            if miss:
                raise ValueError(f"Evo cache {r['key']} missing keys: {sorted(miss)}")
            L = int(r["length"])
            for fld in ("vespag_v2", "thermompnn25"):
                arr = z[fld]
                if arr.shape != (L, 20) or not np.isfinite(arr).all():
                    raise ValueError(f"Evo cache {r['key']} bad {fld}: {arr.shape}")
            for fld in ("prosst_ss", "esm3_st"):
                arr = z[fld]
                if arr.shape != (L,) or not np.isfinite(arr).all():
                    raise ValueError(f"Evo cache {r['key']} bad {fld}: {arr.shape}")

    # Strictly validate all QM pairs (NO missing field defaults, NO silent drops)
    raw_pairs = [json.loads(ln) for ln in args.pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs = []
    for row in raw_pairs:
        if int(row["raw_index"]) not in train_idx_set:
            raise RuntimeError(f"QM key {row['key']} raw_index {row['raw_index']} not in train_indices.npy!")
        validate_pair_record(row, int(row["length"]))
        if not strict_pareto_accepts(
            row,
            min_dg_gain=float(dcfg["pareto_min_dg_gain"]),
            max_dg_gain=float(dcfg["pareto_max_dg_gain"]),
            max_winner_dg=float(dcfg["pareto_max_winner_dg"]),
            min_dth_sum=float(dcfg["pareto_min_dth_sum"]),
            min_dvg=float(dcfg["pareto_min_dvg"]),
        ):
            raise ValueError(f"QM pair {row.get('pair_id')} failed strict Pareto gate at train load")
        pairs.append(row)
    if not pairs:
        raise ValueError("No valid QM pairs loaded")

    # Separate deterministic RNG streams
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed + 11)
    sft_rng = random.Random(seed + 23)
    gen = torch.Generator(device=device).manual_seed(seed + 37)

    mm = RawEnzymeMmap(args.enzyme_mmap)
    general_pool = MmapPool(args.general_mmap, max_release_date=str(fp["general_max_release_date"]))
    if len(general_pool) != int(fp["general_count"]):
        raise RuntimeError(f"General pool len {len(general_pool)} != expected {fp['general_count']}")

    policy, kind = load_checkpoint(args.stage2_ckpt, device)
    if kind != "v3_stage2":
        raise ValueError(f"Expected v3_stage2 checkpoint, got {kind}")
    if not verify_encoder_frozen(policy, args.encoder_weights):
        raise RuntimeError("Gate-0 failed: starting checkpoint encoder differs from official encoder!")
    enc_snap = {k: v.detach().cpu().clone() for k, v in policy.ligandmpnn.state_dict().items()}
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    # Mandatory online 4-judge scorer (NO silent fallback!)
    online_scorer = _load_online_scorer(args.online_scorer_script, device)
    qm_cache, qm_cache_s = _build_qm_enc_cache(policy, pairs, mm, device)
    print(
        f"[M5.1 Init] evo={len(evo_rows)} pairs={len(pairs)} qm_keys={len(qm_cache)} "
        f"qm_cache_s={qm_cache_s}s general={len(general_pool)} rss={_rss_gib():.2f}GiB",
        flush=True,
    )

    val_rows_raw = load_v41_rows(args.val_manifest, args.detail_metadata)
    if args.val_limit > 0:
        if not args.smoke:
            raise ValueError("--val-limit is only permitted with --smoke")
        val_rows_raw = val_rows_raw[: args.val_limit]
    val_items = _prepare_val_items(val_rows_raw, args.val_source_root, device)
    probes = _build_fixed_probe(val_items, general_pool, device, seed=seed + 503)

    ad_params = [p for p in policy.adapter_parameters() if p.requires_grad]
    dec_params = list(policy.decoder_parameters())
    trainable = ad_params + dec_params
    optimizer = torch.optim.AdamW(
        [
            {"params": ad_params, "lr": lr_adapter, "weight_decay": float(rcfg["weight_decay"])},
            {"params": dec_params, "lr": lr_decoder, "weight_decay": float(rcfg["weight_decay"])},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=float(rcfg["eta_min"]))

    grpo_cfg = GRPOConfig(
        group_size=int(gcfg["group_size"]),
        clip_eps=float(gcfg["clip_eps"]),
        kl_beta=float(gcfg["kl_beta"]),
        sft_anchor_weight=0.0,
        v2_rounds=int(gcfg["v2_rounds"]),
        v2_refine_rounds=int(gcfg["v2_refine_rounds"]),
        v2_remask_frac=float(gcfg["v2_remask_frac"]),
        v2_shell_bonus=float(gcfg["v2_shell_bonus"]),
        eval_mask_fraction=float(gcfg["eval_mask_fraction"]),
    )

    evo_deck = EpochDeck(len(evo_rows), seed=seed + 101)
    qm_deck = ClusterPairDeck(pairs, seed=seed + 211, group_key="pdb_id")

    start_step = 1
    updates = 0
    val_history: list[dict] = []
    ckpt_index: list[dict] = []
    hist_fh_mode = "w"
    if args.resume is not None:
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(st["policy"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"]) + 1
        updates = int(st["updates"])
        evo_deck.load_state_dict(st["evo_deck"])
        qm_deck.load_state_dict(st["qm_deck"])
        sft_rng.setstate(st["sft_rng_state"])
        np_rng.bit_generator.state = st["np_rng_state"]
        torch.set_rng_state(st["torch_cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(st["torch_cuda_rng"], device)
        gen.set_state(st["gen_state"].to("cpu"))
        val_history = list(st["val_history"])
        ckpt_index = list(st["ckpt_index"])
        hist_fh_mode = "a"
        print(f"[M5.1 Resume] resumed at step={start_step} updates={updates}", flush=True)

    train_hist_path = out_dir / "train_history.jsonl"
    trace_path = out_dir / "sampling_trace.jsonl"
    val_csv_path = out_dir / "validation_history.csv"
    ckpt_idx_path = out_dir / "checkpoint_index.json"

    def record_validation(cur_step: int, cur_upd: int, ckpt_name: str | None) -> dict:
        enc_ok = bool(verify_encoder_frozen(policy, enc_snap))
        pr_stats = _eval_kl_probe(policy, ref_policy, probes, device)
        if args.skip_val:
            vm = {"n_val": 0, "pkt_rec": 0.0, "in_family_pkt_rec": 0.0, "nov_pkt_rec": 0.0, "chn_rec": 0.0, "pkt_div": 0.0, "chn_div": 0.0, "val_elapsed_s": 0.0}
        else:
            vm = _eval_v41_validation(policy, val_items, vcfg, device)
        row = {"step": cur_step, "updates": cur_upd, "ckpt": ckpt_name, "encoder_frozen": enc_ok, **vm, **pr_stats}
        val_history.append(row)
        print(
            f"[M5.1 VAL step={cur_step} upd={cur_upd}] pkt={row['pkt_rec']:.2f}% in={row['in_family_pkt_rec']:.2f}% "
            f"nov={row['nov_pkt_rec']:.2f}% chn={row['chn_rec']:.2f}% pdiv={row['pkt_div']:.2f}% cdiv={row['chn_div']:.2f}% "
            f"probeKL={row['probe_kl_ref_to_policy']:.5f} (p95={row['probe_kl_p95']:.5f}) enc_ok={enc_ok} ({row['val_elapsed_s']}s)",
            flush=True,
        )
        return row

    if args.resume is None and 0 in val_steps:
        record_validation(0, 0, "init_v4_2_base")
        _write_val_csv(val_csv_path, val_history)

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    init_ad_gate = float(policy.adapter.gate.detach().abs().mean().item())
    lambda_qm = float(dcfg["lambda_qm"])
    qm_denom = grad_accum // interleave_every
    sft_weight = float(gcfg["sft_replay_weight"])
    sft_ls = float(gcfg["sft_label_smoothing"])
    max_rss = float(vcfg["max_rss_gib"])

    qm_valid_in_window = 0
    window_evo_seen = []
    window_qm_seen = []
    peak_rss_gib = _rss_gib()

    with train_hist_path.open(hist_fh_mode, encoding="utf-8") as hfh, trace_path.open(hist_fh_mode, encoding="utf-8") as tfh:
        for step in range(start_step, total_steps + 1):
            ts = time.monotonic()
            evo_idx, evo_epoch = evo_deck.next_index()
            row_evo = evo_rows[evo_idx]
            feat = _fetch_enzyme_feat(mm, int(row_evo["raw_index"]), device)
            mask = feat["mask"]
            valid = mask.bool() & feat["chain_mask"].bool()
            wt_S = feat["S"][0]
            L = int(wt_S.shape[0])

            with np.load(args.evo_cache_dir / f"{row_evo['key']}.npz") as z:
                vg_tab = z["vespag_v2"].astype(np.float32)
                th_tab = z["thermompnn25"].astype(np.float32)
                prosst_ss = z["prosst_ss"]
                esm3_st = z["esm3_st"]

            policy.eval()
            with torch.no_grad():
                enc_pol = policy.encode(feat)
                cands = policy.sample_v2(
                    enc_pol, mask, valid,
                    samples=grpo_cfg.group_size,
                    inside=float(gcfg["rollout_inside_temp"]),
                    outside=float(gcfg["rollout_outside_temp"]),
                    rounds=grpo_cfg.v2_rounds,
                    refine_rounds=grpo_cfg.v2_refine_rounds,
                    remask_frac=grpo_cfg.v2_remask_frac,
                    shell_bonus=grpo_cfg.v2_shell_bonus,
                    seed=seed + step,
                )

            cands_np = cands.clamp(0, 19).cpu().numpy()
            wt_np = wt_S.clamp(0, 19).cpu().numpy()
            pos_arange = np.arange(L)
            vg_scores = np.array([float(vg_tab[pos_arange, cands_np[g]].mean()) for g in range(grpo_cfg.group_size)])
            gates = compute_thermompnn_hinge_gates(
                cands_np, wt_np, th_tab,
                floor=float(ecfg["thermompnn_hinge_floor"]),
                scale=float(ecfg["thermompnn_hinge_scale"]),
                min_gate=float(ecfg["thermompnn_hinge_min_gate"]),
            )
            ca = feat["X"][0, :, 1, :].detach().cpu().numpy()
            Y_loc = feat["Y"][0].detach().cpu().numpy()
            Ym_loc = feat["Y_m"][0].detach().cpu().numpy()
            d_lig = (np.linalg.norm(ca[:, None, :] - Y_loc, axis=-1) + (1.0 - Ym_loc) * 1e6).min(axis=-1)
            pkt_bool = (d_lig <= 7.5) & (mask[0].cpu().numpy() > 0.5)
            if pkt_bool.sum() < 4:
                pkt_bool = np.ones(L, dtype=bool)
            pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, np_rng)
            if not (np.isfinite(pr_scores).all() and np.isfinite(e3_scores).all()):
                raise RuntimeError(f"Non-finite online scorer output at step {step} for {row_evo['key']}")

            r_fit = (
                float(ecfg["w_vespag"]) * rank_percentiles(vg_scores)
                + float(ecfg["w_prosst"]) * rank_percentiles(pr_scores)
                + float(ecfg["w_esm3"]) * rank_percentiles(e3_scores)
            )
            rewards = (r_fit * gates).astype(np.float32)
            reward_std = float(np.std(rewards))
            loss_rl, grpo_stats = grpo_loss_for_group(
                policy, ref_policy, feat, wt_S, valid[0], cands, rewards, grpo_cfg, generator=gen
            )
            loss_sft, sft_idx = _general_sft_step(policy, general_pool, device, sft_rng, gen, sft_ls)
            sft_val = float(loss_sft.item()) if loss_sft is not None else 0.0
            loss_evo = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)
            if not torch.isfinite(loss_evo):
                raise RuntimeError(f"Non-finite evo loss at step {step}: {loss_evo}")
            (loss_evo / grad_accum).backward()
            window_evo_seen.append(row_evo["key"])

            qm_pair_id = None
            qm_pdb = None
            qm_dpo_val = None
            qm_kl_val = None
            qm_tot_val = None
            if step % interleave_every == 0:
                p_idx, p_group, p_epoch = qm_deck.next_pair_index()
                row_qm = pairs[p_idx]
                ce = qm_cache[row_qm["key"]]
                y_w = torch.tensor([[AA20_TO_IDX[c] for c in row_qm["winner_seq"]]], dtype=torch.long, device=device)
                y_l = torch.tensor([[AA20_TO_IDX[c] for c in row_qm["loser_seq"]]], dtype=torch.long, device=device)
                loss_qm, qm_dpo_val, qm_kl_val = strict_pocket_qm_dpo_loss(
                    policy, ref_policy,
                    tuple(t.to(device) for t in ce["static_enc"]),
                    ce["mask"].to(device), ce["valid"].to(device),
                    y_w, y_l, row_qm["shell_positions"], float(row_qm["dG_gain"]),
                    beta=float(dcfg["beta"]), kl_weight=float(dcfg["kl_weight"]),
                    pocket_only=bool(dcfg["pocket_only"]), max_context_keep=float(dcfg["max_context_keep"]),
                    margin_norm=float(dcfg["margin_norm"]), min_margin_weight=float(dcfg["min_margin_weight"]),
                    max_margin_weight=float(dcfg["max_margin_weight"]),
                    generator=gen, X=ce["X"].to(device), ctx48=tuple(t.to(device) for t in ce["ctx48"]),
                )
                if loss_qm is None:
                    raise RuntimeError(f"Strict pocket QM-DPO returned None for pre-validated pair {row_qm['pair_id']}")
                if not torch.isfinite(loss_qm):
                    raise RuntimeError(f"Non-finite QM loss at step {step}: {loss_qm}")
                qm_tot_val = float(loss_qm.item())
                qm_pair_id = row_qm["pair_id"]
                qm_pdb = p_group
                ((lambda_qm * loss_qm) / qm_denom).backward()
                qm_valid_in_window += 1
                window_qm_seen.append(qm_pair_id)

            grad_norm = None
            lr_ad_cur = float(optimizer.param_groups[0]["lr"])
            lr_dec_cur = float(optimizer.param_groups[1]["lr"])
            committed = False
            if step % grad_accum == 0:
                if qm_valid_in_window != qm_denom:
                    raise RuntimeError(f"Expected {qm_denom} QM terms in window ending step {step}, got {qm_valid_in_window}")
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(rcfg["max_grad_norm"])).item())
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm at step {step}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                committed = True
                qm_valid_in_window = 0
                window_evo_seen.clear()
                window_qm_seen.clear()

            rss_now = _rss_gib()
            peak_rss_gib = max(peak_rss_gib, rss_now)
            if rss_now > max_rss:
                raise RuntimeError(f"RSS {rss_now:.2f} GiB exceeded limit {max_rss:.2f} GiB at step {step}")
            vram_peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0

            rec_log = {
                "step": step,
                "updates": updates,
                "committed": committed,
                "lr_adapter": lr_ad_cur,
                "lr_decoder": lr_dec_cur,
                "grpo_kl_k3": round(float(grpo_stats["kl_k3"]), 6),
                "grpo_ratio_mean": round(float(grpo_stats.get("ratio_mean", 1.0)), 6),
                "reward_std": round(reward_std, 6),
                "gate_active_frac": round(float((gates < 0.999).mean()), 4),
                "sft_loss": round(sft_val, 5),
                "qm_dpo_pure": round(qm_dpo_val, 5) if qm_dpo_val is not None else None,
                "qm_kl_ref_to_policy": round(qm_kl_val, 6) if qm_kl_val is not None else None,
                "qm_loss_total": round(qm_tot_val, 5) if qm_tot_val is not None else None,
                "grad_norm": round(grad_norm, 5) if grad_norm is not None else None,
                "ad_gate_abs_mean": round(float(policy.adapter.gate.detach().abs().mean().item()), 6),
                "step_s": round(time.monotonic() - ts, 3),
                "rss_gib": rss_now,
                "vram_peak_gib": vram_peak_gib,
            }
            hfh.write(json.dumps(rec_log) + "\n")
            tfh.write(json.dumps({
                "step": step, "committed": committed, "evo_key": row_evo["key"],
                "evo_c30": row_evo["c30_id"], "evo_epoch": evo_epoch,
                "sft_general_idx": sft_idx, "qm_pair_id": qm_pair_id, "qm_pdb": qm_pdb,
            }) + "\n")
            if step == 1 or step % 100 == 0 or step == total_steps:
                hfh.flush()
                tfh.flush()
                print(
                    f"[M5.1 {step:4d}/{total_steps} upd={updates:3d}] kl3={rec_log['grpo_kl_k3']:.5f} "
                    f"rstd={reward_std:.3f} sft={sft_val:.3f} qm_dpo={qm_dpo_val if qm_dpo_val is not None else -1:.3f} "
                    f"rss={rss_now:.1f}G vram={vram_peak_gib:.1f}G ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

            if step in save_steps:
                cname = f"step_{step:04d}.pt"
                cpath = policy.save_checkpoint(out_dir / cname)
                ckpt_index.append({
                    "name": cname, "path": str(cpath), "sha256": sha256_file(cpath),
                    "step": step, "updates": updates, "resumable": False, "kind": "inference",
                })
                ckpt_idx_path.write_text(json.dumps(ckpt_index, indent=2) + "\n", encoding="utf-8")

            if step in val_steps and step != 0:
                record_validation(step, updates, f"step_{step:04d}.pt" if step in save_steps else None)
                _write_val_csv(val_csv_path, val_history)

            if args.save_resume_at > 0 and step == args.save_resume_at:
                if step % grad_accum != 0:
                    raise ValueError("--save-resume-at must align with grad_accum boundary")
                rst = {
                    "step": step, "updates": updates,
                    "policy": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "evo_deck": evo_deck.state_dict(),
                    "qm_deck": qm_deck.state_dict(),
                    "sft_rng_state": sft_rng.getstate(),
                    "np_rng_state": np_rng.bit_generator.state,
                    "torch_cpu_rng": torch.get_rng_state(),
                    "torch_cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "gen_state": gen.get_state().cpu(),
                    "val_history": val_history,
                    "ckpt_index": ckpt_index,
                }
                _save_resume_state(out_dir / "resume_state.pt", rst)
                print(f"[M5.1 ResumeSave] saved resume_state.pt at step={step} upd={updates}", flush=True)

    # Gate 0 final assertion
    if not verify_encoder_frozen(policy, enc_snap):
        raise RuntimeError("FATAL: encoder parameters diverged during M5.1 post-training!")

    last_path = policy.save_checkpoint(out_dir / "last.pt")
    last_sha = sha256_file(last_path)
    ckpt_index.append({
        "name": "last.pt", "path": str(last_path), "sha256": last_sha,
        "step": total_steps, "updates": updates, "resumable": False, "kind": "inference",
    })

    # Pre-registered best.pt selection (only across saved checkpoints with full validation)
    best_row = None
    if not args.skip_val and args.val_limit == 0:
        cand_rows = [r for r in val_history if r.get("step", 0) in save_steps and r.get("ckpt")]
        best_row, audited = select_best_checkpoint(
            cand_rows,
            expected_n=int(vcfg["n_total"]),
            pocket_div_range=tuple(vcfg["pocket_div_range"]),
            full_div_range=tuple(vcfg["full_div_range"]),
            min_novel_pkt_rec=float(vcfg["min_novel_pkt_rec"]),
            min_in_family_pkt_rec=float(vcfg["min_in_family_pkt_rec"]),
            min_full_rec=float(vcfg["min_full_rec"]),
            tie_tol_pp=float(vcfg["tie_tol_pp"]),
            k800_probe_kl=args.k800_probe_kl,
            kl_probe_mult=float(vcfg["kl_probe_mult"]),
            kl_probe_abs_slack=float(vcfg["kl_probe_abs_slack"]),
        )
        # Merge guardrail statuses back into val_history for CSV export
        by_step = {r["step"]: r for r in audited}
        for vr in val_history:
            if vr["step"] in by_step:
                vr["guardrail_ok"] = by_step[vr["step"]]["guardrail_ok"]
                vr["reject_reasons"] = by_step[vr["step"]]["reject_reasons"]
        _write_val_csv(val_csv_path, val_history)
        if best_row is not None:
            src_best = out_dir / str(best_row["ckpt"])
            dst_best = out_dir / "best.pt"
            if src_best.is_file():
                import shutil
                shutil.copy2(src_best, dst_best)
                ckpt_index.append({
                    "name": "best.pt", "path": str(dst_best), "sha256": sha256_file(dst_best),
                    "step": int(best_row["step"]), "updates": int(best_row["updates"]),
                    "selected_from": best_row["ckpt"], "resumable": False, "kind": "inference",
                })

    ckpt_idx_path.write_text(json.dumps(ckpt_index, indent=2) + "\n", encoding="utf-8")
    protocol = {
        "experiment": f"V4.2-M5.1-{args.run_profile}",
        "algorithm_note": gcfg["algorithm_note"],
        "init_stage2_ckpt": str(args.stage2_ckpt),
        "init_stage2_sha256": init_sha,
        "train_indices_sha256": train_idx_sha,
        "evo_pool_sha256": sha256_file(args.evo_pool),
        "pairs_file_sha256": sha256_file(args.pairs_file),
        "n_evo_ready": len(evo_rows),
        "n_qm_pairs": len(pairs),
        "n_qm_unique_pdbs": len({p["pdb_id"] for p in pairs}),
        "qm_cache_build_s": qm_cache_s,
        "general_count": len(general_pool),
        "total_steps": total_steps,
        "grad_accum": grad_accum,
        "planned_updates": planned_updates,
        "updates": updates,
        "lr_adapter": lr_adapter,
        "lr_decoder": lr_decoder,
        "seed": seed,
        "online_modeb": True,
        "init_adapter_gate_abs_mean": round(init_ad_gate, 6),
        "final_adapter_gate_abs_mean": round(float(policy.adapter.gate.detach().abs().mean().item()), 6),
        "encoder_bitwise_unchanged": True,
        "last_sha256": last_sha,
        "best_selected": best_row["ckpt"] if best_row else None,
        "peak_rss_gib": round(peak_rss_gib, 3),
        "vram_peak_gib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3) if device.type == "cuda" else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "smoke": bool(args.smoke),
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"DONE M5.1 -> {out_dir} (last={last_sha[:12]}, best={protocol['best_selected']}, {protocol['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
