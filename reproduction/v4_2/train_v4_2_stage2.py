#!/usr/bin/env python3
"""V4.2 Base Stage 2: Enzyme V4.1 Train (37,956), 60,000 steps.

Adapted from the verified V4-Data Stage-2 trainer that produced V4.1 Base.
The frozen V4.1 split is enforced by restricting the legacy 38,299-row mmap
pool to `train_indices.npy` (37,956); checkpoint initialisation comes from the
V4.2 Stage-1 output. Model architecture, loss, optimizer, curriculum masking,
balanced weighting and hyperparameters are inherited from the V4.1 run.
Periodic validation uses V4.1-val.1 and writes `val_v41_curve.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = THIS_DIR.parents[1]
_LEGACY_SCRIPTS = _REPO_ROOT / "reproduction/v3_two_stage/scripts"
_MODELS_DIR = _REPO_ROOT / "reproduction/v3_two_stage/models"
sys.path[:0] = [str(THIS_DIR), str(_MODELS_DIR), str(_LEGACY_SCRIPTS), str(_REPO_ROOT)]

from train_v3_stage1_base import (
    DEVICE,
    ENCODER_WEIGHTS,
    EXPECTED_ENC_SHA,
    MmapPool,
    sha256_file,
)
from train_v3_stage2_enzyme import (
    WeightedDeck,
    eval_panel_s2,
    fetch_pool_item_48,
    precompute_val_static_s2,
)
from train_v3_stage2_v31 import compute_stage2_v31_loss
from v3_stage2_model import build_v3_stage2_from_stage1, encode_stage2
from v41_validation import (
    DEFAULT_DETAIL_METADATA,
    DEFAULT_VAL_MANIFEST,
    DEFAULT_VAL_SOURCE_ROOT,
    VAL_VERSION,
    load_v41_with_48,
)

ENZ_V4_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/train_enzyme_v4_pre202508_quota_v1")
DEFAULT_GENERAL_MMAP = Path("/data_raid2/lyzhao/v23_mmap_datasets/general_v41")
DEFAULT_TRAIN_INDICES = Path("/data_raid2/lyzhao/v41_val_20261218/train_indices.npy")
EXPECTED_V41_TRAIN_COUNT = 37956
EXPECTED_V41_IN_FAMILY = 186
EXPECTED_V41_NOVEL_FAMILY = 157
EXPECTED_V4_S_SHA = "063d3a94cffee4101831ce260b5cae566ddb7bac9a41f37ed7f1f85a0c4636a9"
V4_CAT_MASK_BIN = ENZ_V4_MMAP / "catalytic_cores" / "catalytic_mask.bin"
EXPECTED_V4_CAT_SHA = "f55b4e7eacd2cfe8c61a969239c7b9fdf04f5128163499d4f71a76adb9cbcde3"


def gpu_temp_c(gpu_id: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", str(gpu_id)],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 50


def thermal_guard_gpu(gpu_id: int, high: int = 78, resume: int = 68) -> None:
    t = gpu_temp_c(gpu_id)
    if t >= high:
        print(f"[ThermalGuard GPU {gpu_id}] Temp {t}C >= {high}C, cooling to {resume}C...", flush=True)
        while t > resume:
            time.sleep(15)
            t = gpu_temp_c(gpu_id)
        print(f"[ThermalGuard GPU {gpu_id}] Resumed at {t}C", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=0, help="Physical PCI GPU ID for thermal monitoring")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--phase2a-steps", type=int, default=42000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-adapter", type=float, default=2.0e-4)
    ap.add_argument("--lr-gate", type=float, default=2.0e-4)
    ap.add_argument("--gate-wd", type=float, default=0.01)
    ap.add_argument("--lr-dec", type=float, default=3.0e-5)
    ap.add_argument("--cat-pin-prob", type=float, default=0.0, help="Phase 2A real-DB catalytic pinning prob")
    ap.add_argument("--phase2b-cat-pin-prob", type=float, default=0.0, help="Phase 2B catalytic pinning prob")
    ap.add_argument("--no-aniso-scaffold-first", action="store_true")
    ap.add_argument("--pocket-weight", type=float, default=1.6)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--remask-prob", type=float, default=0.40)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--resume-every", type=int, default=5000)
    ap.add_argument("--milestone-step", type=int, default=50000, help="Save extra milestone ckpt (e.g., 50k for 1:1 vs old Stage 2)")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument(
        "--weight-preset",
        choices=["legacy", "balanced"],
        default="legacy",
        help="legacy: V3-style modality boosts + loss sample_weight; balanced: V4-calibrated modality boosts + sample_weight inside sampler",
    )
    ap.add_argument("--dataset-dir", type=Path, default=ENZ_V4_MMAP)
    ap.add_argument("--train-indices", type=Path, default=None)
    ap.add_argument("--general-mmap", type=Path, default=DEFAULT_GENERAL_MMAP)
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--expected-stage1-sha", type=str, default=None)
    ap.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    ap.add_argument("--val-detail-metadata", type=Path, default=DEFAULT_DETAIL_METADATA)
    ap.add_argument("--val-source-root", type=Path, default=DEFAULT_VAL_SOURCE_ROOT)
    ap.add_argument("--expected-s-sha", type=str, default=EXPECTED_V4_S_SHA)
    ap.add_argument("--expected-cat-sha", type=str, default=EXPECTED_V4_CAT_SHA)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 8
        args.phase2a_steps = 5
        args.warmup = 2
        args.val_every = 4
        args.resume_every = 4
        args.milestone_step = 6

    enz_mmap = args.dataset_dir.resolve()
    stage1_ckpt = args.stage1_ckpt.resolve()
    cat_mask_bin = enz_mmap / "catalytic_cores" / "catalytic_mask.bin"
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(ENCODER_WEIGHTS) == EXPECTED_ENC_SHA, "Official LigandMPNN encoder SHA mismatch!"
    assert stage1_ckpt.is_file(), f"Missing V4.2 Stage-1 checkpoint: {stage1_ckpt}"
    actual_stage1_sha = sha256_file(stage1_ckpt)
    if args.expected_stage1_sha:
        assert actual_stage1_sha == args.expected_stage1_sha, "V4.2 Stage-1 checkpoint SHA mismatch!"
    if args.expected_s_sha:
        assert sha256_file(enz_mmap / "S.bin") == args.expected_s_sha, "V4 S.bin SHA mismatch!"

    cat_mm = None
    if args.cat_pin_prob > 0.0 or args.phase2b_cat_pin_prob > 0.0:
        assert cat_mask_bin.is_file(), f"Missing V4 catalytic mask bin: {cat_mask_bin}"
        if args.expected_cat_sha:
            assert sha256_file(cat_mask_bin) == args.expected_cat_sha, "V4 catalytic_mask.bin SHA mismatch!"
        total_res = int(np.load(enz_mmap / "offsets.npy")[-1, 0])
        cat_mm = np.memmap(cat_mask_bin, dtype=np.uint8, mode="r", shape=(total_res,))
        print(f"Loaded verified V4 catalytic_mask.bin ({total_res:,} residues, sum={int(cat_mm.sum()):,})", flush=True)

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    t0 = time.monotonic()

    gen_pool = MmapPool(args.general_mmap, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(enz_mmap, limit=0)
    enzyme_pool_raw_count = len(enz_pool)
    if args.train_indices is not None:
        train_indices_path = args.train_indices.resolve()
        allowed = np.load(train_indices_path)
        if allowed.ndim != 1 or not np.issubdtype(allowed.dtype, np.integer):
            raise ValueError(f"train_indices must be 1-D integer array: {train_indices_path}")
        allowed_list = [int(x) for x in allowed.tolist()]
        if len(allowed_list) != len(set(allowed_list)):
            raise ValueError("duplicate indices in train_indices")
        if not allowed_list or min(allowed_list) < 0 or max(allowed_list) >= enzyme_pool_raw_count:
            raise ValueError("train_indices out of range for enzyme mmap pool")
        all_meta = enz_pool.meta
        enz_pool.indices = allowed_list
        enz_pool.meta = [all_meta[i] for i in allowed_list]
        if not args.smoke:
            if len(enz_pool) != EXPECTED_V41_TRAIN_COUNT:
                raise ValueError(f"expected {EXPECTED_V41_TRAIN_COUNT} V4.1 training rows, got {len(enz_pool)}")
            tier_counts = {tier: sum(int(m.get("tier") or 0) == tier for m in enz_pool.meta) for tier in (1, 2)}
            if tier_counts != {1: 14826, 2: 23130}:
                raise ValueError(f"unexpected V4.1 train tier counts: {tier_counts}")
    if args.smoke:
        positions = list(range(len(enz_pool)))
        t1 = [i for i in positions if int(enz_pool.meta[i].get("tier") or 0) == 1][:32]
        t2 = [i for i in positions if int(enz_pool.meta[i].get("tier") or 0) == 2][:32]
        picked = sorted(set(t1 + t2))
        enz_pool.indices = [enz_pool.indices[i] for i in picked]
        enz_pool.meta = [enz_pool.meta[i] for i in picked]
    print(
        f"Loaded V4.2 enzyme train subset: {len(enz_pool):,} entries "
        f"(raw pool {enzyme_pool_raw_count:,}) | General V4.1 pool: {len(gen_pool):,} entries",
        flush=True,
    )

    if args.weight_preset == "balanced":
        # V4 already expanded short_peptide 5.46x and multi_ligand 2.25x while T1 catalytic_metal shrank slightly.
        # Keep gentle boosts on covalent & catalytic_metal and apply sample_weight directly in sampler probability
        # so Tier-1 crystals & Swiss-Prot Tier-2 lead Phase 2A without half-gradient wasted draws on TrEMBL (0.5).
        mod_boost = {
            "covalent": 1.6,
            "catalytic_metal": 1.25,
            "multi_ligand": 1.1,
            "short_peptide": 1.1,
            "organic_small_mol": 1.0,
        }
        ec1_boost = 1.3
        sw_in_sampler = True
    else:
        mod_boost = {"covalent": 2.0, "multi_ligand": 1.5, "short_peptide": 1.5, "organic_small_mol": 1.25}
        ec1_boost = 1.4
        sw_in_sampler = False

    idx_all, w_all, idx_t1, w_t1 = [], [], [], []
    tier_w_sum = {1: 0.0, 2: 0.0}
    mod_w_2a, mod_w_2b = {}, {}
    for i, m in enumerate(enz_pool.meta):
        mod = str(m.get("modality") or "")
        ec1 = str(m.get("ec1") or "")
        tier = int(m.get("tier") or 0)
        mult = mod_boost.get(mod, 1.0)
        if ec1 == "1":
            mult *= ec1_boost
        w_2a = mult * float(m.get("sample_weight", 1.0)) if sw_in_sampler else mult
        idx_all.append(i)
        w_all.append(w_2a)
        tier_w_sum[tier] = tier_w_sum.get(tier, 0.0) + w_2a
        mod_w_2a[mod] = mod_w_2a.get(mod, 0.0) + w_2a
        if tier == 1:
            idx_t1.append(i)
            w_t1.append(mult)
            mod_w_2b[mod] = mod_w_2b.get(mod, 0.0) + mult
    tot_2a = max(sum(w_all), 1e-9)
    tot_2b = max(sum(w_t1), 1e-9)
    print(
        f"  Preset={args.weight_preset} (sw_in_sampler={sw_in_sampler}) | "
        f"Phase 2A pool={len(idx_all):,} (T1 share={tier_w_sum.get(1,0)/tot_2a*100:.1f}%, T2 share={tier_w_sum.get(2,0)/tot_2a*100:.1f}%) | "
        f"Phase 2B pure T1={len(idx_t1):,}",
        flush=True,
    )
    print(
        "  Effective 2A mod shares: "
        + ", ".join(f"{k}={v/tot_2a*100:.1f}%" for k, v in sorted(mod_w_2a.items())),
        flush=True,
    )
    print(
        "  Effective 2B mod shares: "
        + ", ".join(f"{k}={v/tot_2b*100:.1f}%" for k, v in sorted(mod_w_2b.items())),
        flush=True,
    )

    deck_2a = WeightedDeck(idx_all, w_all, args.seed + 1)
    deck_2b = WeightedDeck(idx_t1, w_t1, args.seed + 2)
    deck_gen = WeightedDeck(list(range(len(gen_pool))), [1.0] * len(gen_pool), args.seed + 3)

    model, adapter = build_v3_stage2_from_stage1(
        DEVICE, ENCODER_WEIGHTS, stage1_ckpt, hidden_dim=192, num_decoder_layers=6
    )
    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}

    ref_model = copy.deepcopy(model).to(DEVICE)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    resume_path = out_dir / "resume.pt"
    resume_ckpt = None
    start_step = 0
    if args.resume:
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume requested but resume.pt is missing: {resume_path}")
        resume_ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_step = int(resume_ckpt["step"])
        model.load_state_dict(resume_ckpt["model"], strict=True)
        adapter.load_state_dict(resume_ckpt["adapter"], strict=True)
        if not 0 < start_step < args.steps:
            raise ValueError(f"resume step {start_step} outside (0, {args.steps})")
        print(f"Resuming V4.2 Stage-2 policy/adapter from step {start_step}", flush=True)

    dec_params = list(model.decoder_parameters())
    gate_params = [adapter.gate]
    ad_other_params = [p for n, p in adapter.named_parameters() if n != "gate"]
    all_train_params = ad_other_params + gate_params + dec_params

    proto = {
        "tag": args.tag,
        "dataset": str(enz_mmap),
        "dataset_version": "V4.1 Enzyme Train (37,956-row subset of frozen 38,299-row raw pool)",
        "dataset_raw_count": enzyme_pool_raw_count,
        "dataset_train_count": len(enz_pool),
        "train_indices": str(args.train_indices.resolve()) if args.train_indices is not None else None,
        "train_indices_sha256": sha256_file(args.train_indices) if args.train_indices is not None else None,
        "general_mmap": str(args.general_mmap.resolve()),
        "general_count": len(gen_pool),
        "dataset_s_sha256": sha256_file(enz_mmap / "S.bin"),
        "cat_mask_sha256": sha256_file(cat_mask_bin) if cat_mm is not None else None,
        "init_stage1_ckpt": str(stage1_ckpt),
        "init_stage1_sha256": actual_stage1_sha,
        "encoder_sha256": EXPECTED_ENC_SHA,
        "encoder_frozen": True,
        "blind_65_sealed": True,
        "val_version": VAL_VERSION,
        "val_manifest": str(args.val_manifest),
        "val_manifest_sha256": sha256_file(args.val_manifest),
        "resumed_from_step": start_step,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [{args.tag}] V4.2 Enzyme V4.1 Train ({len(enz_pool):,}) | steps={args.steps} "
        f"(2A={args.phase2a_steps}, 2B={args.steps - args.phase2a_steps}) "
        f"| lr_ad={args.lr_adapter:.1e} lr_gt={args.lr_gate:.1e} lr_dec={args.lr_dec:.1e} "
        f"| cat_pin={args.cat_pin_prob}/{args.phase2b_cat_pin_prob} kl={args.kl_weight} pw={args.pocket_weight} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": ad_other_params, "lr": args.lr_adapter, "weight_decay": 0.01},
        {"params": gate_params, "lr": args.lr_gate, "weight_decay": args.gate_wd},
        {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
    ])

    def lr_fn(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(args.warmup, 1))
        prog = min(max((step - args.warmup) / max(args.steps - args.warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_fn, lr_fn, lr_fn])

    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        scheduler.load_state_dict(resume_ckpt["scheduler"])
        q_ptr = int(resume_ckpt.get("q_ptr", 0))
    else:
        q_ptr = 0

    val_cases = load_v41_with_48(
        args.val_manifest,
        args.val_detail_metadata,
        args.val_source_root,
        smoke=args.smoke,
    )
    if not args.smoke:
        val_count = len(val_cases)
        if val_count != EXPECTED_V41_IN_FAMILY + EXPECTED_V41_NOVEL_FAMILY:
            raise ValueError(f"expected 343 V4.1-val.1 rows, got {val_count}")
        val_in = sum(case["subset"] == "val_v3_in_family" for case in val_cases)
        val_novel = sum(case["subset"] == "val_v3_novel_fam" for case in val_cases)
        if (val_in, val_novel) != (EXPECTED_V41_IN_FAMILY, EXPECTED_V41_NOVEL_FAMILY):
            raise ValueError(f"unexpected V4.1-val.1 subsets: in_family={val_in}, novel_family={val_novel}")
    val_pre = precompute_val_static_s2(model, val_cases, is_val128=False)
    if resume_ckpt is not None:
        curve_val = list(resume_ckpt.get("curve_val", []))
        best_nov = float(resume_ckpt.get("best_nov", 0.0))
        best_ov = float(resume_ckpt.get("best_ov", 0.0))
    else:
        v0_val = eval_panel_s2(model, adapter, val_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
        print(
            f"[Step 0 {args.tag}] {VAL_VERSION} pkt={v0_val['mean']['pocket_recovery']*100:.2f}% "
            f"in={v0_val.get('in_family_pkt_mean',0)*100:.2f}% nov={v0_val.get('novel_fam_pkt_mean',0)*100:.2f}% "
            f"chn={v0_val['mean']['chain_recovery']*100:.2f}% loo={v0_val.get('oracle_loo_mean',0)*100:.2f}% "
            f"gate={float(adapter.gate.detach().abs().mean().item()):.4f} n={v0_val['n']}",
            flush=True,
        )
        curve_val = [{"step": 0, "phase": "init_stage1", **v0_val}]
        best_nov = v0_val.get("novel_fam_pkt_mean", 0.0)
        best_ov = v0_val["mean"]["pocket_recovery"]

    quota_pattern = [True] * 15 + [False] * 5  # 75% Enzyme V4 + 25% Plan A
    ce_buf, kl_buf, pin_cnt, enz_cnt = [], [], 0, 0
    t_log = time.monotonic()

    for step in range(start_step + 1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard_gpu(args.gpu_id, 78, 68)
        in_phase2b = step > args.phase2a_steps
        cur_pin_prob = args.phase2b_cat_pin_prob if in_phase2b else args.cat_pin_prob

        model.train()
        model.ligandmpnn.eval()
        adapter.train()

        optimizer.zero_grad(set_to_none=True)
        step_ce, step_kl = 0.0, 0.0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            cat_core = None
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, ctx48, mask, native, valid, meta = fetch_pool_item_48(
                    enz_pool, idx, jitter_sigma=jitter, generator=gen
                )
                sw = 1.0 if (in_phase2b or sw_in_sampler) else float(meta.get("sample_weight", 1.0))
                if cat_mm is not None and cur_pin_prob > 0.0:
                    raw_i = enz_pool.indices[idx]
                    r0, r1 = int(enz_pool.offsets[raw_i, 0]), int(enz_pool.offsets[raw_i + 1, 0])
                    cat_core = torch.from_numpy(np.array(cat_mm[r0:r1], copy=True)).to(device=DEVICE).bool().unsqueeze(0)
                enz_cnt += 1
            else:
                idx = deck_gen.next()
                feat, ctx48, mask, native, valid, meta = fetch_pool_item_48(
                    gen_pool, idx, jitter_sigma=0.0, generator=gen
                )
                sw = 1.0

            with torch.no_grad():
                st = model.encode_static(feat)
            enc = encode_stage2(model, adapter, st, feat["X"], ctx48)
            loss, c_val, k_val, used_pin = compute_stage2_v31_loss(
                model, ref_model, st, enc, mask, native, valid,
                is_enzyme=is_enz,
                cat_core=cat_core,
                cat_pin_prob=cur_pin_prob,
                no_aniso_scaffold_first=args.no_aniso_scaffold_first,
                pocket_weight=args.pocket_weight,
                kl_weight=args.kl_weight,
                remask_prob=args.remask_prob,
                generator=gen,
            )
            if used_pin:
                pin_cnt += 1
            if loss.requires_grad:
                (loss * sw / args.batch_size).backward()
            step_ce += c_val / args.batch_size
            step_kl += k_val / args.batch_size

        active_params = [p for p in all_train_params if p.requires_grad and p.grad is not None]
        torch.nn.utils.clip_grad_norm_(active_params, 1.0)
        optimizer.step()
        scheduler.step()
        ce_buf.append(step_ce)
        kl_buf.append(step_kl)

        if step == 1 or step % 1000 == 0 or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(ce_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V4"
            g_abs = float(adapter.gate.detach().abs().mean().item())
            g_max = float(adapter.gate.detach().abs().max().item())
            pin_pct = (pin_cnt * 100.0 / max(enz_cnt, 1)) if enz_cnt else 0.0
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[{args.tag} {step:5d}/{args.steps} {phase_tag}] ce={mean(ce_buf):.4f} kl={mean(kl_buf):.4f} "
                f"gate={g_abs:.4f}(max={g_max:.4f}) pin={pin_pct:.1f}% "
                f"lr_ad={optimizer.param_groups[0]['lr']:.1e} lr_dec={optimizer.param_groups[2]['lr']:.1e} "
                f"spd={rate:.2f}it/s T={gpu_temp_c(args.gpu_id)}C ETA={eta_h:.2f}h",
                flush=True,
            )
            ce_buf.clear()
            kl_buf.clear()
            pin_cnt = enz_cnt = 0
            t_log = time.monotonic()

        if step == args.phase2a_steps and args.phase2a_steps < args.steps:
            p2a_path = out_dir / f"v4_2_stage2_phase2a_{args.phase2a_steps}.pt"
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, p2a_path)
            print(f"  >>> Saved Phase 2A milestone: {p2a_path}", flush=True)

        if step == args.milestone_step and args.milestone_step < args.steps:
            ms_path = out_dir / f"v4_2_stage2_step{args.milestone_step}.pt"
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, ms_path)
            print(f"  >>> Saved milestone ckpt: {ms_path}", flush=True)

        if step % args.resume_every == 0 and step < args.steps:
            tmp = out_dir / "resume.pt.tmp"
            torch.save({
                "step": step,
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "q_ptr": q_ptr,
                "curve_val": curve_val,
                "best_nov": best_nov,
                "best_ov": best_ov,
            }, tmp)
            tmp.replace(resume_path)

        if step % args.val_every == 0 or step == args.steps:
            phase_tag = "2B-T1" if in_phase2b else "2A-V4"
            rv41 = eval_panel_s2(model, adapter, val_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
            rv41["gate_abs_max"] = round(float(adapter.gate.detach().abs().max().item()), 5)
            curve_val.append({"step": step, "phase": phase_tag, **rv41})
            (out_dir / "val_v41_curve.json").write_text(json.dumps(curve_val, indent=2) + "\n", encoding="utf-8")

            nv_p = rv41.get("novel_fam_pkt_mean", 0.0)
            ov_p = rv41["mean"]["pocket_recovery"]
            bm = rv41.get("by_modality_pkt_mean", {})
            base_nov = curve_val[0].get("novel_fam_pkt_mean", 0.0)
            print(
                f"  >>> [VAL {VAL_VERSION} {args.tag} step={step:5d}] pkt={ov_p*100:.2f}% "
                f"in={rv41.get('in_family_pkt_mean',0)*100:.2f}% nov={nv_p*100:.2f}% (d={(nv_p-base_nov)*100:+.2f}) "
                f"chn={rv41['mean']['chain_recovery']*100:.2f}% loo={rv41.get('oracle_loo_mean',0)*100:.2f}% | "
                f"met={bm.get('catalytic_metal',0)*100:.2f}% cov={bm.get('covalent',0)*100:.2f}% "
                f"multi={bm.get('multi_ligand',0)*100:.2f}% pep={bm.get('short_peptide',0)*100:.2f}% | "
                f"gate={rv41['gate_abs_mean']:.4f}(max={rv41['gate_abs_max']:.4f}) n={rv41['n']}",
                flush=True,
            )
            if nv_p > best_nov:
                best_nov = nv_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "best_valv41_novel.pt")
            if ov_p > best_ov:
                best_ov = ov_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "best_valv41_overall.pt")

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    assert enc_unchanged, "Official LigandMPNN encoder changed unexpectedly!"
    last_path = out_dir / "v4_2_stage2_last.pt"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, last_path)

    summary = {
        "tag": args.tag,
        "dataset": str(enz_mmap),
        "dataset_version": "V4.1 Enzyme Train",
        "dataset_train_count": len(enz_pool),
        "general_mmap": str(args.general_mmap.resolve()),
        "general_count": len(gen_pool),
        "init_stage1_ckpt": str(stage1_ckpt),
        "init_stage1_sha256": actual_stage1_sha,
        "steps": args.steps,
        "phase2a_steps": args.phase2a_steps,
        "smoke": bool(args.smoke),
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "encoder_bitwise_unchanged": enc_unchanged,
        "final_gate_abs_mean": round(float(adapter.gate.detach().abs().mean().item()), 5),
        "final_gate_abs_max": round(float(adapter.gate.detach().abs().max().item()), 5),
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "val_version": VAL_VERSION,
        "val_n": len(val_cases),
        "val_v41_final": curve_val[-1],
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [{args.tag}] COMPLETE ({summary['elapsed_hours']}h, enc_frozen={enc_unchanged}, gate={summary['final_gate_abs_mean']:.4f}) ===", flush=True)


if __name__ == "__main__":
    main()
