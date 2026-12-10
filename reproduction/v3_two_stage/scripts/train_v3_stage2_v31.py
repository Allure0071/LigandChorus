#!/usr/bin/env python3
"""LigandChorus V3.1 Stage-2 Trainer (supports isolated single-variable probes & full 100k+ V3.1 runs).

Clean flag-controlled upgrades over formal Stage 2 (`train_v3_stage2_enzyme.py`):
  1. Adapter Gate Release (`--adapter-warmup-steps`, `--lr-gate`, `--gate-init`, `--gate-wd`):
     - Optional initial decoder-frozen warmup so 48-atom CatalyticShellAdapter wakes up before the
       3.99M decoder absorbs all enzyme gradient.
     - Dedicated param group for `adapter.gate` with zero weight decay and higher lr_gate.
  2. Catalytic-Core-Pinned Training (`--cat-pin-prob`, `--cat-mask-bin`, `--no-aniso-scaffold-first`):
     - Reads 100% real-DB residue-verified `catalytic_mask.bin` (14,004/31,634 enzymes, ZERO AI
       pseudo-labels) byte-aligned 1:1 with `train_enzyme_v3_31634`.
     - Keeps simplified 2-branch objective (Masked Diffusion + Self-Conditioned Remask):
       * Pins real catalytic core R_fix unmasked with prob `cat_pin_prob` (e.g. 0.80; 0.20 dropout)
         across BOTH diffusion (incl. low-t inside-out initiation) and self-conditioned remask.
       * Excludes pinned R_fix from CE loss (pure conditioning context, matching Road B-1 inference).
       * Optionally removes reversed scaffold-first anisotropic masking (`--no-aniso-scaffold-first`).
  3. Matched LR cosine horizon (`--cosine-total-steps`) so 20k probes follow the exact Steps 1..20k
     LR trajectory of 50k formal Stage 2 for 1:1 controlled comparison.
  4. Fast post-run Road B-1 sequence probe on EnzBench-Dev (35) & EnzBench-CatInpaint (48) (locked/unlocked).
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
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(THIS_DIR)]

from train_v3_stage1_base import (
    DEVICE,
    ENCODER_WEIGHTS,
    EXPECTED_ENC_SHA,
    GEN_MMAP,
    MmapPool,
    read_rss_gb,
    sha256_file,
)
from train_v3_stage2_enzyme import (
    ENZ_MMAP,
    EXPECTED_STAGE1_SHA,
    STAGE1_CKPT,
    WeightedDeck,
    eval_panel_s2,
    fetch_pool_item_48,
    load_val128_with_48,
    load_val_v3_with_48,
    precompute_val_static_s2,
)
from v3_stage2_model import ADAPTER_CTX_ATOMS, build_v3_stage2_from_stage1, encode_stage2

DEFAULT_CAT_MASK_BIN = Path("/data_raid2/yxhuang/catalytic_db_20261209/train_v3_catalytic_cores/catalytic_mask.bin")
EXPECTED_CAT_MASK_SHA = "f0a3fa9b2c2a00cb68653e317c8fe44caae9be03bab080c23488666210be8430"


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


def compute_stage2_v31_loss(
    model,
    ref_model,
    static_enc,
    encoded,
    mask,
    native,
    valid,
    *,
    is_enzyme: bool,
    cat_core: torch.Tensor | None,
    cat_pin_prob: float,
    no_aniso_scaffold_first: bool,
    pocket_weight: float,
    kl_weight: float,
    remask_prob: float,
    generator: torch.Generator,
):
    """Simplified 2-branch objective: Catalytic-Core-Pinned Masked Diffusion + Self-Conditioned Remask."""
    shell = encoded[4]
    pw = pocket_weight if is_enzyme else 1.0
    do_remask = float(torch.rand((), device=DEVICE, generator=generator).item()) < remask_prob

    # Decide whether to pin verified real catalytic core R_fix on this draw
    use_pin = (
        is_enzyme
        and cat_pin_prob > 0.0
        and cat_core is not None
        and bool(cat_core.any())
        and (float(torch.rand((), device=DEVICE, generator=generator).item()) < cat_pin_prob)
    )
    pin = (cat_core & valid) if use_pin else torch.zeros_like(valid)
    designable = valid & ~pin
    if not bool(designable.any()):
        pin = torch.zeros_like(valid)
        designable = valid
        use_pin = False

    if not do_remask:
        if use_pin:
            # Cover BOTH near-full-mask Road B-1 initiation (40% U(0, 0.20)) AND full trajectory (60% U(0, 0.95))
            if float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.40:
                t_base = 0.20 * float(torch.rand((), device=DEVICE, generator=generator).item())
            else:
                t_base = 0.95 * float(torch.rand((), device=DEVICE, generator=generator).item())
            p_keep = torch.full_like(mask, t_base)
        else:
            if float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.5:
                t_base = float(torch.rand((), device=DEVICE, generator=generator).item())
            else:
                t_base = 0.30 + 0.65 * float(torch.rand((), device=DEVICE, generator=generator).item())

            use_aniso = (
                (not no_aniso_scaffold_first)
                and bool((shell & valid).any())
                and (float(torch.rand((), device=DEVICE, generator=generator).item()) < 0.5)
            )
            if use_aniso:
                p_out = min(max(t_base + 0.15, 0.0), 1.0)
                p_shell = min(max(t_base - 0.15, 0.0), 1.0)
                p_keep = torch.where(shell, torch.full_like(mask, p_shell), torch.full_like(mask, p_out))
            else:
                p_keep = torch.full_like(mask, t_base)

        u = torch.rand(native.shape, device=DEVICE, generator=generator)
        keep = (designable & (u < p_keep)) | pin
        masked = designable & ~keep
        if not bool(masked.any()):
            first_v = designable & (designable.long().cumsum(dim=1) == 1)
            masked = first_v
            keep = (valid & ~masked) | pin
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

        return ce_loss + kl_weight * kl_loss, float(ce_loss.item()), float(kl_loss.item()), use_pin

    # Self-conditioned remask polish branch (strictly protects pinned R_fix from remasking)
    t0 = 0.35 + 0.55 * float(torch.rand((), device=DEVICE, generator=generator).item())
    u0 = torch.rand(native.shape, device=DEVICE, generator=generator)
    keep0 = (designable & (u0 < t0)) | pin
    masked0 = designable & ~keep0
    if not bool(masked0.any()):
        first_v = designable & (designable.long().cumsum(dim=1) == 1)
        masked0 = first_v
        keep0 = (valid & ~masked0) | pin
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
        if use_pin:
            cand = torch.where(pin, native, cand)

        chosen_p = probs0.gather(-1, cand.clamp_max(19).unsqueeze(-1)).squeeze(-1)
        n_des = int(designable.sum().item())
        r_frac = 0.12 + 0.25 * float(torch.rand((), device=DEVICE, generator=generator).item())
        k_remask = max(1, min(n_des, int(round(n_des * r_frac))))
        # Never remask pinned R_fix or non-designable positions
        ranks = chosen_p.masked_fill(~designable, 2.0).argsort(dim=-1, descending=False, stable=True).argsort(dim=-1)
        to_remask = designable & (ranks < k_remask)
        noisy1 = cand.masked_fill(to_remask, model.mask_token)
        noisy1 = noisy1.masked_fill(~valid, model.mask_token)
        if use_pin:
            noisy1 = torch.where(pin, native, noisy1)
        clock1 = (valid & ~to_remask).sum(-1).float() / valid.sum(-1).clamp_min(1).float()

    logits1 = model.decode(encoded, mask, noisy1, clock1).float()
    ce_all = F.cross_entropy(logits1[designable], native[designable], reduction="none")
    bw = torch.where(to_remask[designable], 1.0, 0.3) * torch.where(shell[designable], pw, 1.0)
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

    return ce_loss + kl_weight * kl_loss, float(ce_loss.item()), float(kl_loss.item()), use_pin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=2, help="Physical GPU ID for thermal monitoring")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--cosine-total-steps", type=int, default=50000, help="Cosine schedule horizon (50k matches Stage 2)")
    ap.add_argument("--phase2a-steps", type=int, default=35000)
    ap.add_argument("--batch-size", type=int, default=4)
    # Adapter gate release knobs
    ap.add_argument("--adapter-warmup-steps", type=int, default=0, help="Freeze decoder for first N steps to wake adapter")
    ap.add_argument("--lr-adapter", type=float, default=2.0e-4)
    ap.add_argument("--lr-gate", type=float, default=2.0e-4)
    ap.add_argument("--gate-wd", type=float, default=0.01)
    ap.add_argument("--gate-init", type=float, default=0.0)
    ap.add_argument("--lr-dec", type=float, default=3.0e-5)
    # Catalytic-core pinning knobs
    ap.add_argument("--cat-pin-prob", type=float, default=0.0)
    ap.add_argument("--cat-mask-bin", type=Path, default=DEFAULT_CAT_MASK_BIN)
    ap.add_argument("--no-aniso-scaffold-first", action="store_true")
    # Shared loss/schedule knobs
    ap.add_argument("--pocket-weight", type=float, default=1.6)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--remask-prob", type=float, default=0.40)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--resume-every", type=int, default=5000)
    ap.add_argument("--skip-val128", action="store_true", help="Evaluate only official val_v3 (skip legacy val128)")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 8
        args.cosine_total_steps = 12
        args.phase2a_steps = 5
        args.warmup = 2
        args.adapter_warmup_steps = min(args.adapter_warmup_steps, 4)
        args.val_every = 4
        args.resume_every = 4

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha256_file(ENCODER_WEIGHTS) == EXPECTED_ENC_SHA, "Official LigandMPNN encoder SHA mismatch!"
    assert sha256_file(STAGE1_CKPT) == EXPECTED_STAGE1_SHA, "Stage-1 Base checkpoint SHA mismatch!"

    cat_mm = None
    if args.cat_pin_prob > 0.0:
        assert args.cat_mask_bin.is_file(), f"Missing catalytic mask bin: {args.cat_mask_bin}"
        assert sha256_file(args.cat_mask_bin) == EXPECTED_CAT_MASK_SHA, "catalytic_mask.bin SHA mismatch!"
        total_res = int(np.load(ENZ_MMAP / "offsets.npy")[-1, 0])
        cat_mm = np.memmap(args.cat_mask_bin, dtype=np.uint8, mode="r", shape=(total_res,))
        print(f"Loaded verified catalytic_mask.bin ({total_res:,} residues, sum={int(cat_mm.sum()):,})", flush=True)

    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    t0 = time.monotonic()

    gen_pool = MmapPool(GEN_MMAP, limit=16 if args.smoke else 0)
    enz_pool = MmapPool(ENZ_MMAP, limit=16 if args.smoke else 0)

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

    model, adapter = build_v3_stage2_from_stage1(
        DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6
    )
    if args.gate_init != 0.0:
        with torch.no_grad():
            adapter.gate.fill_(args.gate_init)

    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}

    ref_model = copy.deepcopy(model).to(DEVICE)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    dec_params = list(model.decoder_parameters())
    gate_params = [adapter.gate]
    ad_other_params = [p for n, p in adapter.named_parameters() if n != "gate"]
    all_train_params = ad_other_params + gate_params + dec_params

    proto = {
        "tag": args.tag,
        "init_stage1_sha256": EXPECTED_STAGE1_SHA,
        "encoder_sha256": EXPECTED_ENC_SHA,
        "encoder_frozen": True,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [{args.tag}] steps={args.steps}/{args.cosine_total_steps} ad_warmup={args.adapter_warmup_steps} "
        f"lr_ad={args.lr_adapter:.1e} lr_gate={args.lr_gate:.1e} (init={args.gate_init}, wd={args.gate_wd}) "
        f"lr_dec={args.lr_dec:.1e} | cat_pin={args.cat_pin_prob} no_aniso={args.no_aniso_scaffold_first} remask={args.remask_prob} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": ad_other_params, "lr": args.lr_adapter, "weight_decay": 0.01},
        {"params": gate_params, "lr": args.lr_gate, "weight_decay": args.gate_wd},
        {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
    ])

    def lr_fn_adapter(step: int) -> float:
        if step < args.warmup:
            return float(step + 1) / float(max(args.warmup, 1))
        prog = min(max((step - args.warmup) / max(args.cosine_total_steps - args.warmup, 1), 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def lr_fn_decoder(step: int) -> float:
        if step < args.adapter_warmup_steps:
            return 0.0
        s_eff = step - args.adapter_warmup_steps
        if s_eff < args.warmup:
            return float(s_eff + 1) / float(max(args.warmup, 1))
        rem = max(args.cosine_total_steps - args.adapter_warmup_steps - args.warmup, 1)
        prog = min(max((s_eff - args.warmup) / rem, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_fn_adapter, lr_fn_adapter, lr_fn_decoder])

    valv3_cases = load_val_v3_with_48(smoke=args.smoke)
    valv3_pre = precompute_val_static_s2(model, valv3_cases, is_val128=False)
    v0_v3 = eval_panel_s2(model, adapter, valv3_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
    if not args.skip_val128:
        val128_cases, val128_keys, val128_ctx48 = load_val128_with_48(smoke=args.smoke)
        val128_pre = precompute_val_static_s2(model, val128_cases, is_val128=True, ctx48_list=val128_ctx48)
        v0_128 = eval_panel_s2(model, adapter, val128_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
        curve_128 = [{"step": 0, "phase": "init_stage1", **v0_128}]
    else:
        val128_pre = None
        curve_128 = []
    print(
        f"[Step 0 {args.tag}] val_v3 pkt={v0_v3['mean']['pocket_recovery']*100:.2f}% "
        f"in={v0_v3.get('in_family_pkt_mean',0)*100:.2f}% nov={v0_v3.get('novel_fam_pkt_mean',0)*100:.2f}% "
        f"chn={v0_v3['mean']['chain_recovery']*100:.2f}% loo={v0_v3.get('oracle_loo_mean',0)*100:.2f}% "
        f"gate={float(adapter.gate.detach().abs().mean().item()):.4f}",
        flush=True,
    )

    curve_v3 = [{"step": 0, "phase": "init_stage1", **v0_v3}]
    best_nov = v0_v3.get("novel_fam_pkt_mean", 0.0)
    best_ov = v0_v3["mean"]["pocket_recovery"]

    quota_pattern = [True] * 15 + [False] * 5
    q_ptr = 0
    ce_buf, kl_buf, pin_cnt, enz_cnt = [], [], 0, 0
    t_log = time.monotonic()

    for step in range(1, args.steps + 1):
        if step % 300 == 1:
            thermal_guard_gpu(args.gpu_id, 78, 68)
        in_phase2b = step > args.phase2a_steps
        in_ad_warmup = step <= args.adapter_warmup_steps

        for p in dec_params:
            p.requires_grad = not in_ad_warmup
        model.train(not in_ad_warmup)
        model.ligandmpnn.eval()
        adapter.train()

        optimizer.zero_grad(set_to_none=True)
        step_ce, step_kl, step_has_enz = 0.0, 0.0, False
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            cat_core = None
            if is_enz:
                step_has_enz = True
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, ctx48, mask, native, valid, meta = fetch_pool_item_48(
                    enz_pool, idx, jitter_sigma=jitter, generator=gen
                )
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
                if cat_mm is not None:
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
                cat_pin_prob=args.cat_pin_prob,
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

        if args.smoke and step in (1, args.adapter_warmup_steps + 1, args.adapter_warmup_steps + 2):
            ad_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in ad_other_params if p.grad is not None))
            gt_gn = float(adapter.gate.grad.norm().item()) if adapter.gate.grad is not None else 0.0
            dec_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in dec_params if p.grad is not None))
            print(
                f"[SMOKE step={step} ad_warmup={in_ad_warmup} has_enz={step_has_enz}] ad_gn={ad_gn:.5f} gate_gn={gt_gn:.5f} dec_gn={dec_gn:.5f}",
                flush=True,
            )
            if in_ad_warmup:
                assert dec_gn == 0.0 and (not step_has_enz or gt_gn > 0.0), f"Warmup grad check failed! ad={ad_gn} gt={gt_gn} dec={dec_gn}"
            else:
                assert dec_gn > 0.0 and (not step_has_enz or gt_gn > 0.0), f"Joint grad check failed! ad={ad_gn} gt={gt_gn} dec={dec_gn}"

        active_params = [p for p in all_train_params if p.requires_grad and p.grad is not None]
        torch.nn.utils.clip_grad_norm_(active_params, 1.0)
        optimizer.step()
        scheduler.step()
        ce_buf.append(step_ce)
        kl_buf.append(step_kl)

        if step == 1 or step % 1000 == 0 or step == args.adapter_warmup_steps or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(ce_buf) / dt
            phase_tag = "AD-WARM" if in_ad_warmup else ("2B-T1" if in_phase2b else "2A-V3")
            g_abs = float(adapter.gate.detach().abs().mean().item())
            g_max = float(adapter.gate.detach().abs().max().item())
            pin_pct = (pin_cnt * 100.0 / max(enz_cnt, 1)) if enz_cnt else 0.0
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[{args.tag} {step:5d}/{args.steps} {phase_tag}] ce={mean(ce_buf):.4f} kl={mean(kl_buf):.4f} "
                f"gate={g_abs:.4f}(max={g_max:.4f}) pin={pin_pct:.1f}% "
                f"lr_ad={optimizer.param_groups[0]['lr']:.1e} lr_gt={optimizer.param_groups[1]['lr']:.1e} lr_dec={optimizer.param_groups[2]['lr']:.1e} "
                f"spd={rate:.2f}it/s T={gpu_temp_c(args.gpu_id)}C ETA={eta_h:.2f}h",
                flush=True,
            )
            ce_buf.clear()
            kl_buf.clear()
            pin_cnt = enz_cnt = 0
            t_log = time.monotonic()

        if step == args.phase2a_steps and args.phase2a_steps < args.steps:
            p2a_path = out_dir / f"stage2_v31_phase2a_{args.phase2a_steps}.pt"
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, p2a_path)
            print(f"  >>> Saved Phase 2A milestone: {p2a_path}", flush=True)

        if step % args.resume_every == 0 and step < args.steps:
            torch.save(
                {
                    "step": step,
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                out_dir / "resume.pt",
            )

        if step % args.val_every == 0 or step == args.steps:
            phase_tag = "AD-WARM" if in_ad_warmup else ("2B-T1" if in_phase2b else "2A-V3")
            rv3 = eval_panel_s2(model, adapter, valv3_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
            rv3["gate_abs_max"] = round(float(adapter.gate.detach().abs().max().item()), 5)
            curve_v3.append({"step": step, "phase": phase_tag, **rv3})
            (out_dir / "val_v3_curve.json").write_text(json.dumps(curve_v3, indent=2) + "\n", encoding="utf-8")
            if val128_pre is not None:
                r128 = eval_panel_s2(model, adapter, val128_pre, inside=0.28, outside=0.38, rounds=3, refine=1, sb=0.0, with_loo=True)
                curve_128.append({"step": step, "phase": phase_tag, **r128})
                (out_dir / "val128_curve.json").write_text(json.dumps(curve_128, indent=2) + "\n", encoding="utf-8")

            nv_p = rv3.get("novel_fam_pkt_mean", 0.0)
            ov_p = rv3["mean"]["pocket_recovery"]
            bm = rv3.get("by_modality_pkt_mean", {})
            print(
                f"  >>> [VAL {args.tag} step={step:5d}] val_v3 pkt={ov_p*100:.2f}% "
                f"in={rv3.get('in_family_pkt_mean',0)*100:.2f}% nov={nv_p*100:.2f}% (d={(nv_p-v0_v3.get('novel_fam_pkt_mean',0))*100:+.2f}) "
                f"chn={rv3['mean']['chain_recovery']*100:.2f}% loo={rv3.get('oracle_loo_mean',0)*100:.2f}% | "
                f"met={bm.get('catalytic_metal',0)*100:.2f}% cov={bm.get('covalent',0)*100:.2f}% "
                f"multi={bm.get('multi_ligand',0)*100:.2f}% pep={bm.get('short_peptide',0)*100:.2f}% | "
                f"gate={rv3['gate_abs_mean']:.4f}(max={rv3['gate_abs_max']:.4f})",
                flush=True,
            )
            if nv_p > best_nov:
                best_nov = nv_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "best_valv3_novel.pt")
            if ov_p > best_ov:
                best_ov = ov_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "best_valv3_overall.pt")

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    assert enc_unchanged, "Official LigandMPNN encoder changed unexpectedly!"
    last_path = out_dir / "stage2_v31_last.pt"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, last_path)

    summary = {
        "tag": args.tag,
        "steps": args.steps,
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "encoder_bitwise_unchanged": enc_unchanged,
        "final_gate_abs_mean": round(float(adapter.gate.detach().abs().mean().item()), 5),
        "final_gate_abs_max": round(float(adapter.gate.detach().abs().max().item()), 5),
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "val_v3_final": curve_v3[-1],
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [{args.tag}] COMPLETE ({summary['elapsed_hours']}h, enc_frozen={enc_unchanged}, gate={summary['final_gate_abs_mean']:.4f}) ===", flush=True)


if __name__ == "__main__":
    main()
