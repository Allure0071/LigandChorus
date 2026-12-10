#!/usr/bin/env python3
"""Controlled Ablation: LigandChorus V3 Stage-2 WITHOUT CatalyticShellAdapter (Adapter OFF vs ON).

Strict 1:1 matched control against `train_v3_stage2_enzyme.py`:
  - Identical locked Stage-1 Base initialization (`stage1_last.pt`, SHA256 verified)
  - Identical 100% bitwise-frozen official LigandMPNN encoder (`ctx=25`)
  - Identical 50,000 steps (Phase 2A 35k V3 + Phase 2B 15k Tier-1 crystal polish), batch_size=4,
    seeds, data decks, quota pattern, lr_dec=3e-5, weight_decay=0.01, warmup=500, cosine decay,
    pocket_weight=1.6, kl_weight=0.25, remask_prob=0.40
  - ONLY difference: CatalyticShellAdapter is completely disabled (zero-gate frozen, excluded from
    optimizer, bypassed during forward pass -> strictly 0 adapter contribution).
  - Post-training evaluates val_v3 curves (every 5k), dual-mode calibration, and EnzBench-Dev
    (skips deprecated Apo ESMFold; True-Holo Protenix Road B-1 / Road A run separately).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from statistics import mean
import sys
import time

import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(THIS_DIR)]

from train_v3_stage1_base import (
    DEVICE,
    ENCODER_WEIGHTS,
    EXPECTED_ENC_SHA,
    GEN_MMAP,
    MmapPool,
    gpu2_temp_c,
    read_rss_gb,
    sha256_file,
    thermal_guard,
)
from train_v3_stage2_enzyme import (
    ENZ_MMAP,
    EXPECTED_STAGE1_SHA,
    STAGE1_CKPT,
    WeightedDeck,
    calibrate_dual_mode_s2,
    compute_stage2_loss,
    eval_panel_s2,
    evaluate_enzbench_dev_s2,
    fetch_pool_item_48,
    load_val128_with_48,
    load_val_v3_with_48,
    precompute_val_static_s2,
)
from v3_stage2_model import build_v3_stage2_from_stage1, encode_stage2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/data_raid2/yxhuang/v3_two_stage_20261204/stage2_noadapter_ablation_192d6L"),
    )
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--phase2a-steps", type=int, default=35000)
    ap.add_argument("--batch-size", type=int, default=4)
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

    # Identical modality/EC weighting as formal Stage 2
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

    # Build identically so global RNG & checkpoint schema match Stage 2, then freeze adapter at gate=0
    model, adapter = build_v3_stage2_from_stage1(
        DEVICE, ENCODER_WEIGHTS, STAGE1_CKPT, hidden_dim=192, num_decoder_layers=6
    )
    for p in adapter.parameters():
        p.requires_grad = False
    adapter.eval()
    assert bool((adapter.gate.detach() == 0).all()), "Adapter gate must be identically zero!"

    enc_snap = {k: v.detach().cpu().clone() for k, v in model.ligandmpnn.state_dict().items()}
    ad_snap = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    # Frozen Stage-1 Base decoder copy for non-pocket forward KL anti-forgetting anchor
    ref_model = copy.deepcopy(model).to(DEVICE)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    dec_params = list(model.decoder_parameters())
    n_dec = sum(p.numel() for p in dec_params)

    proto = {
        "stage": "V3_Stage2_NoAdapter_Ablation",
        "adapter_enabled": False,
        "init_stage1_ckpt": str(STAGE1_CKPT),
        "init_stage1_sha256": EXPECTED_STAGE1_SHA,
        "encoder_sha256": EXPECTED_ENC_SHA,
        "encoder_frozen": True,
        "adapter_params_trained": 0,
        "decoder_params": n_dec,
        "curriculum": {
            "phase2a": f"1..{args.phase2a_steps}: 75% Enzyme V3 ({len(idx_all)}, tier2 jitter=0.15A, mod_boost={mod_boost}, EC1=1.4x) + 25% Clean Plan A",
            "phase2b": f"{args.phase2a_steps+1}..{args.steps}: 75% Pure Tier-1 Crystal Enzymes ({len(idx_t1)}, jitter=0) + 25% Clean Plan A",
        },
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== Stage 2 No-Adapter Ablation | init=stage1_last | enz={len(idx_all)} T1={len(idx_t1)} gen={len(gen_pool)} "
        f"| adapter=DISABLED(0) dec={n_dec:,} (lr={args.lr_dec:.1e}) kl_non_shell={args.kl_weight} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW([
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
    print(
        f"Precomputed validation static: val128={len(val128_pre)}, val_v3={len(valv3_pre)} | RSS={read_rss_gb():.2f} GB",
        flush=True,
    )

    # Verify bitwise equivalence between zero-gate adapter and direct apply_vcb
    with torch.inference_mode():
        _it = valv3_pre[0]
        _st = tuple(x.to(DEVICE) for x in _it["st"])
        _X = _it["X"].to(DEVICE)
        _ctx = tuple(x.to(DEVICE) for x in _it["ctx48"])
        _e_direct = model.apply_vcb(_st)
        _e_wrap = encode_stage2(model, adapter, _st, _X, _ctx)
        assert torch.equal(_e_direct[0], _e_wrap[0]), "Zero-gate adapter is not bitwise identical to direct apply_vcb!"

    # Step 0 check (must match Stage-1 Base identically)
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
        adapter.eval()

        optimizer.zero_grad(set_to_none=True)
        step_ce, step_kl = 0.0, 0.0
        for _ in range(args.batch_size):
            is_enz = quota_pattern[q_ptr % len(quota_pattern)]
            q_ptr += 1
            if is_enz:
                idx = deck_2b.next() if in_phase2b else deck_2a.next()
                jitter = 0.0 if in_phase2b else 0.15
                feat, _ctx48, mask, native, valid, meta = fetch_pool_item_48(
                    enz_pool, idx, jitter_sigma=jitter, generator=gen
                )
                sw = 1.0 if in_phase2b else float(meta.get("sample_weight", 1.0))
            else:
                idx = deck_gen.next()
                feat, _ctx48, mask, native, valid, meta = fetch_pool_item_48(
                    gen_pool, idx, jitter_sigma=0.0, generator=gen
                )
                sw = 1.0

            with torch.no_grad():
                st = model.encode_static(feat)
            # Adapter OFF: direct Stage-1 projection + vCB only
            enc = model.apply_vcb(st)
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
            dec_gn = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in dec_params if p.grad is not None))
            assert dec_gn > 0.0, f"Zero decoder grad detected! dec={dec_gn}"
            assert all(p.grad is None for p in adapter.parameters()), "Adapter unexpectedly received gradient!"
            print(
                f"[SMOKE GRAD CHECK OK] adapter=OFF dec_gn={dec_gn:.5f} VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                flush=True,
            )

        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        optimizer.step()
        scheduler.step()
        ce_buf.append(step_ce)
        kl_buf.append(step_kl)

        if step == 1 or step % 1000 == 0 or step == args.phase2a_steps or step == args.steps or (args.smoke and step % 2 == 0):
            dt = max(time.monotonic() - t_log, 1e-3)
            rate = len(ce_buf) / dt
            phase_tag = "2B-T1" if in_phase2b else "2A-V3"
            eta_h = (args.steps - step) / max(rate, 1e-6) / 3600.0
            print(
                f"[step {step:5d}/{args.steps} {phase_tag} NO-ADAPTER] ce={mean(ce_buf):.4f} kl_ns={mean(kl_buf):.4f} "
                f"gate=0.0000 lr_dec={optimizer.param_groups[0]['lr']:.2e} "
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
                out_dir / f"stage2_noadapter_phase2a_{step}.pt",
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
                f"  >>> [VAL step={step:5d} {phase_tag} NO-ADAPTER] val_v3 pkt={ov_p*100:.2f}% "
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
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "stage2_noadapter_best_valv3_novel.pt")
            if ov_p > best_ov:
                best_ov = ov_p
                torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, out_dir / "stage2_noadapter_best_valv3_overall.pt")

    enc_unchanged = all(torch.equal(enc_snap[k], v.detach().cpu()) for k, v in model.ligandmpnn.state_dict().items())
    ad_unchanged = all(torch.equal(ad_snap[k], v.detach().cpu()) for k, v in adapter.state_dict().items())
    ad_gate_zero = bool((adapter.gate.detach() == 0).all())
    assert enc_unchanged, "Official LigandMPNN encoder changed unexpectedly!"
    assert ad_unchanged and ad_gate_zero, "Adapter unexpectedly changed in No-Adapter ablation!"

    last_path = out_dir / "stage2_noadapter_last.pt"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "adapter": {k: v.cpu() for k, v in adapter.state_dict().items()}}, last_path)

    if args.smoke:
        print(
            f"=== STAGE 2 NO-ADAPTER SMOKE PASSED (enc_frozen={enc_unchanged}, ad_frozen_zero={ad_unchanged and ad_gate_zero}) ===",
            flush=True,
        )
        return

    del ref_model
    torch.cuda.empty_cache()

    print("\n=== Post-Training Step 1: Expanded Dual-Mode Calibration on val128 (matched to Stage 2) ===", flush=True)
    calib = calibrate_dual_mode_s2(model, adapter, val128_pre)
    (out_dir / "stage2_noadapter_calibration.json").write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")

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
            f"  Stage2-NoAdapter [{tag}] | 81-enz pkt={e81['median']['pocket_recovery']*100:.2f}%/{e81['mean']['pocket_recovery']*100:.2f}% "
            f"chn={e81['mean']['chain_recovery']*100:.2f}% | post12={p12['median']['pocket_recovery']*100:.2f}%/{p12['mean']['pocket_recovery']*100:.2f}% "
            f"| cov={cov*100:.2f}% multi={ml*100:.2f}% EC1={ec1*100:.2f}% | nonenz60={n60['median']['pocket_recovery']*100:.2f}%/{n60['pocket_macro_7fam_med']*100:.2f}% "
            f"| {r['timing_ms_mean']} ms ({r['speedup_vs_ar_985_82ms']}x)",
            flush=True,
        )

    final_report = {
        "stage": "V3_Stage2_NoAdapter_Ablation",
        "adapter_enabled": False,
        "init_stage1_sha256": EXPECTED_STAGE1_SHA,
        "encoder_bitwise_unchanged": enc_unchanged,
        "adapter_bitwise_zero": ad_unchanged and ad_gate_zero,
        "last_weights": str(last_path),
        "last_weights_sha256": sha256_file(last_path),
        "elapsed_hours": round((time.monotonic() - t0) / 3600.0, 2),
        "calibration": {"mode_3p1": sel_3p1, "mode_8p2": sel_8p2},
        "enzbench_dev": {"mode_3p1": dev_3p1, "mode_8p2": dev_8p2},
    }
    (out_dir / "stage2_noadapter_final_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== STAGE 2 NO-ADAPTER ABLATION COMPLETE ({final_report['elapsed_hours']} h) -> {out_dir / 'stage2_noadapter_final_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
