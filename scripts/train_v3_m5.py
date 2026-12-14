#!/usr/bin/env python3
"""Path-agnostic Stage-3 M5 (Pareto-Gated Spatial-Decoupled Co-Train) training runner.

Combines:
  - Branch A (Full-Chain Scaffold): Group-Relative Policy Optimization (GRPO) with
    evolutionary consensus rewards x ThermoMPNN-2025 sum(-ddG) stability hinge +
    Clean Plan A memmap SFT replay + Schulman k3 KL anchor.
  - Branch B (Active Pocket): Interleaved Pareto-gated pocket-masked QM-DPO loss.
  - Differential learning rates (`lr_adapter` vs `lr_decoder`) and bitwise frozen
    official LigandMPNN encoder verification.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
for _p in (_SCRIPTS_DIR, _REPO_ROOT):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from ligandchorus.data import MmapPool, load_record, structure_to_feature_dict
from ligandchorus.models import load_checkpoint, sha256_file, verify_encoder_frozen
from ligandchorus.post_training import (
    AA_TO_IDX,
    GRPOConfig,
    QMDPOConfig,
    compute_pocket_qm_dpo_loss,
    compute_thermompnn_hinge_gates,
    grpo_loss_for_group,
    pareto_accepts_pair,
    prepare_policy_for_grpo,
    rank_percentiles,
)
from preference_sampling import PreferencePairSampler

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v3_m5_onpolicy.json"
_METAL_Z = {11, 12, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 42, 74}
_METAL_COORD_IDX = {AA_TO_IDX[a] for a in ("H", "C", "D", "E")}


def _load_catalytic_sites_map(path: Path | None) -> dict[str, list[int]]:
    if path is None:
        return {}
    out: dict[str, list[int]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        key = str(row.get("key", "")).strip()
        pos = (
            row.get("catalytic_positions")
            or row.get("fixed_positions_0based")
            or row.get("fixed_positions")
            or row.get("anchor_positions")
        )
        if key and isinstance(pos, list) and pos:
            out[key] = [int(p) for p in pos]
    return out


def _infer_metal_coord_positions(rec: dict, valid_1d: np.ndarray, wt_np: np.ndarray) -> list[int]:
    """Fallback catalytic-core detector (metal-coordinating H/C/D/E <= 5.0 A) when no site JSONL is supplied."""
    Y = np.asarray(rec.get("Y", np.zeros((0, 3))), dtype=np.float64)
    Yt = np.asarray(rec.get("Y_t", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
    if "Y_m" in rec:
        ym = np.asarray(rec["Y_m"], dtype=np.float64) > 0.5
        Y, Yt = Y[ym], Yt[ym]
    if len(Y) == 0:
        return []
    m_mask = np.isin(Yt, list(_METAL_Z))
    if not bool(m_mask.any()):
        return []
    X = np.asarray(rec["X"], dtype=np.float64)
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    b, c = CA - N, C - CA
    a = np.cross(b, c)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
    d_min = np.minimum(
        np.linalg.norm(cb[:, None, :] - Y[None, m_mask, :], axis=-1),
        np.linalg.norm(CA[:, None, :] - Y[None, m_mask, :], axis=-1),
    ).min(axis=-1)
    sites = [
        int(i)
        for i in np.flatnonzero((d_min <= 5.0) & valid_1d)
        if int(wt_np[i]) in _METAL_COORD_IDX
    ]
    return sites[:12]


def _load_online_scorer(scorer_script: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("_online_modeb_scorer", scorer_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load OnlineModeBScorer module from {scorer_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OnlineModeBScorer(device)


def _build_qm_enc_cache(
    policy,
    pairs: list[dict],
    device: torch.device,
    cat_sites_map: dict[str, list[int]],
    need_cat_sites: bool,
) -> dict:
    cache = {}
    unique_paths = {row["key"]: Path(row["npz_path"]) for row in pairs}
    with torch.no_grad():
        for key, npz_path in unique_paths.items():
            rec = load_record(npz_path)
            feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25, include_ctx48=True)
            static_enc = policy.encode_static(feat)
            valid = (feat["mask"].bool() & feat["chain_mask"].bool()).detach().cpu()
            cat_pos: list[int] = []
            if need_cat_sites:
                cat_pos = cat_sites_map.get(key) or _infer_metal_coord_positions(
                    rec, valid[0].numpy(), feat["S"][0].clamp(0, 19).detach().cpu().numpy()
                )
            cache[key] = {
                "static_enc": tuple(t.detach().cpu() for t in static_enc),
                "X": feat["X"].detach().cpu(),
                "ctx48": tuple(t.detach().cpu() for t in feat["_ctx48"]),
                "mask": feat["mask"].detach().cpu(),
                "valid": valid,
                "cat_positions": cat_pos,
            }
    return cache


def _general_sft_step(
    policy,
    general_pool: MmapPool,
    device: torch.device,
    rng: random.Random,
    gen: torch.Generator,
    *,
    label_smoothing: float = 0.05,
) -> torch.Tensor | None:
    idx = rng.randrange(len(general_pool))
    feat, lm, _ = general_pool.fetch_on_device(idx, device, include_ctx48=True)
    valid = lm & (feat["S"] >= 0) & (feat["S"] < 20)
    if not bool(valid.any()):
        return None
    with torch.no_grad():
        static_enc = policy.encode_static(feat)
    t_frac = 0.85 * float(torch.rand((), device=device, generator=gen).item())
    keep = valid & (torch.rand(valid.shape, device=device, generator=gen) < t_frac)
    masked = valid & (~keep)
    if not bool(masked.any()):
        return None
    noisy = feat["S"].masked_fill(~keep, policy.mask_token)
    clock = keep.sum(-1).float() / valid.sum(-1).clamp_min(1).float()
    enc = policy.encode_from_static(static_enc, feat["X"], feat["_ctx48"])
    logits = policy.decode(enc, feat["mask"], noisy, clock)[:, :, :20].float()
    return F.cross_entropy(logits[masked], feat["S"][masked], label_smoothing=label_smoothing)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="M5 JSON hyperparameter config")
    ap.add_argument("--stage2-ckpt", type=Path, required=True, help="V3 Stage-2 checkpoint (.pt)")
    ap.add_argument("--pairs-file", type=Path, default=None, help="Pareto-gated QM preference pairs JSONL (required unless --lambda-qm 0)")
    ap.add_argument("--evo-pool", type=Path, default=None, help="Evolutionary RL enzyme pool JSONL (required unless --disable-grpo)")
    ap.add_argument("--evo-cache-dir", type=Path, default=None, help="Directory of per-enzyme .npz reward caches")
    ap.add_argument("--general-mmap", type=Path, required=True, help="Clean Plan A MmapPool directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and protocol.json")
    ap.add_argument(
        "--online-scorer-script",
        type=Path,
        default=None,
        help="Optional Python file defining OnlineModeBScorer (ProSST-2048 + ESM3-1.4B). If omitted, scores VespaG + ThermoMPNN cache.",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-release-date", default="2025-07-31")
    ap.add_argument("--seed", type=int, default=None)
    # Phase 2/3 ablation & de-biased sampling flags (all default to exact legacy M5 behavior)
    ap.add_argument("--disable-grpo", action="store_true", help="Disable Branch A GRPO (for QMDPO-only ablation)")
    ap.add_argument("--lambda-qm", type=float, default=None, help="Override qm_dpo.lambda_qm (0.0 runs GRPO-only ablation)")
    ap.add_argument("--interleave-every", type=int, default=None, help="Override qm_dpo.interleave_every")
    ap.add_argument("--sft-replay-weight", type=float, default=None, help="Override grpo.sft_replay_weight")
    ap.add_argument("--lr-adapter", type=float, default=None, help="Override optimization.lr_adapter")
    ap.add_argument("--lr-decoder", type=float, default=None, help="Override optimization.lr_decoder")
    ap.add_argument("--freeze-adapter-gate", action="store_true", help="Freeze policy.adapter.gate during M5")
    ap.add_argument("--freeze-adapter", action="store_true", help="Freeze entire CatalyticShellAdapter during M5")
    ap.add_argument("--cat-pin-prob", type=float, default=0.0, help="Probability of pinning catalytic core during GRPO/QM-DPO (0.0=legacy)")
    ap.add_argument("--cat-sites-jsonl", type=Path, default=None, help="Optional JSONL mapping key -> catalytic_positions for pinning")
    ap.add_argument(
        "--pair-sampling",
        choices=list(PreferencePairSampler.VALID_MODES),
        default="uniform",
        help="QM-DPO preference pair sampling mode (default: uniform)",
    )
    ap.add_argument(
        "--modality-weights",
        default="default",
        help="Modality weights for modality_balanced mode ('default', 'equal', or JSON dict)",
    )
    ap.add_argument("--max-pairs-per-source", type=int, default=0, help="Optional per-source pair cap (0=uncapped)")
    ap.add_argument("--thermal-max-c", type=int, default=78, help="GPU thermal guard pause threshold in C (<=0 disables)")
    ap.add_argument("--thermal-cool-c", type=int, default=68, help="GPU thermal guard resume threshold in C")
    ap.add_argument("--smoke", action="store_true", help="Short 8-step gradient & freeze verification run")
    return ap


def _thermal_guard(device: torch.device, max_c: int, cool_c: int) -> None:
    if max_c <= 0 or device.type != "cuda":
        return
    gpu_idx = device.index if device.index is not None else 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        t = int(out.strip().splitlines()[0].strip())
        if t >= max_c:
            print(f"[THERMAL] GPU {gpu_idx} at {t}C >= {max_c}C, cooling to <= {cool_c}C...", flush=True)
            while t > cool_c:
                time.sleep(10)
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                    text=True,
                    timeout=5,
                )
                t = int(out.strip().splitlines()[0].strip())
    except Exception:
        pass


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg_raw = json.loads(args.config.read_text(encoding="utf-8"))
    opt_cfg = cfg_raw["optimization"]
    grpo_raw = cfg_raw["grpo"]
    evo_cfg = cfg_raw["evo_rewards"]
    qm_raw = cfg_raw["qm_dpo"]

    total_steps = 8 if args.smoke else (args.total_steps or int(opt_cfg["total_steps"]))
    grad_accum = 4 if args.smoke else (args.grad_accum or int(opt_cfg["grad_accum"]))
    seed = int(opt_cfg["seed"]) if args.seed is None else args.seed
    device = torch.device(args.device)

    lambda_qm = float(qm_raw["lambda_qm"]) if args.lambda_qm is None else float(args.lambda_qm)
    interleave_every = int(qm_raw["interleave_every"]) if args.interleave_every is None else int(args.interleave_every)
    sft_weight = float(grpo_raw["sft_replay_weight"]) if args.sft_replay_weight is None else float(args.sft_replay_weight)
    sft_ls = float(grpo_raw["sft_label_smoothing"])
    lr_adapter = float(opt_cfg["lr_adapter"]) if args.lr_adapter is None else float(args.lr_adapter)
    lr_decoder = float(opt_cfg["lr_decoder"]) if args.lr_decoder is None else float(args.lr_decoder)
    cat_pin_prob = float(args.cat_pin_prob)
    if not 0.0 <= cat_pin_prob <= 1.0:
        raise ValueError(f"--cat-pin-prob must be in [0, 1], got {cat_pin_prob}")
    if interleave_every < 1:
        raise ValueError(f"--interleave-every must be >= 1, got {interleave_every}")
    if args.disable_grpo and lambda_qm <= 0.0:
        raise ValueError("Cannot disable both GRPO (--disable-grpo) and QM-DPO (--lambda-qm <= 0)")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    pairs: list[dict] = []
    pair_sampler: PreferencePairSampler | None = None
    pairs_sha256: str | None = None
    if lambda_qm > 0.0:
        if args.pairs_file is None:
            raise ValueError("--pairs-file is required when lambda_qm > 0")
        pairs_sha256 = sha256_file(args.pairs_file)
        raw_pairs = [json.loads(ln) for ln in args.pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pairs = [
            row for row in raw_pairs
            if pareto_accepts_pair(
                float(row["dG_gain"]),
                float(row.get("pocket_dth_sum", 0.0)),
                float(row.get("pocket_dvg", 0.0)),
                min_dg_gain=float(qm_raw["pareto_min_dg_gain"]),
                min_dth_sum=float(qm_raw["pareto_min_dth_sum"]),
                min_dvg=float(qm_raw["pareto_min_dvg"]),
            )
        ]
        if args.smoke:
            pairs = pairs[:12]
        if not pairs:
            raise ValueError("No QM preference pairs passed Pareto gating")
        pair_sampler = PreferencePairSampler(
            pairs,
            mode=args.pair_sampling,
            modality_weights=args.modality_weights,
            max_pairs_per_source=args.max_pairs_per_source,
        )
        pairs = pair_sampler.pairs

    ready_evo: list[dict] = []
    if not args.disable_grpo:
        if args.evo_pool is None or args.evo_cache_dir is None:
            raise ValueError("--evo-pool and --evo-cache-dir are required unless --disable-grpo is set")
        pool_rows = [json.loads(ln) for ln in args.evo_pool.read_text(encoding="utf-8").splitlines() if ln.strip()]
        required_keys = {"vespag_v2", "thermompnn25"}
        if args.online_scorer_script is not None:
            required_keys |= {"prosst_ss", "esm3_st"}
        for row in pool_rows:
            cp = args.evo_cache_dir / f"{row['key']}.npz"
            if cp.is_file():
                with np.load(cp) as z:
                    if required_keys.issubset(set(z.files)):
                        ready_evo.append(row)
            if args.smoke and len(ready_evo) >= 12:
                break
        if not ready_evo:
            raise ValueError(f"No ready evolutionary cache records found in {args.evo_cache_dir}")

    cat_sites_map = _load_catalytic_sites_map(args.cat_sites_jsonl)

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    policy, kind = load_checkpoint(args.stage2_ckpt, device)
    if kind != "v3_stage2":
        raise ValueError(f"Expected a v3_stage2 checkpoint, got '{kind}'")
    enc_snap = {k: v.detach().cpu().clone() for k, v in policy.ligandmpnn.state_dict().items()}
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    prepare_policy_for_grpo(policy)

    if args.freeze_adapter and getattr(policy, "adapter", None) is not None:
        for p in policy.adapter.parameters():
            p.requires_grad_(False)
    elif args.freeze_adapter_gate and getattr(policy, "adapter", None) is not None:
        policy.adapter.gate.requires_grad_(False)

    online_scorer = (
        _load_online_scorer(args.online_scorer_script, device)
        if (args.online_scorer_script and not args.disable_grpo)
        else None
    )
    general_pool = MmapPool(args.general_mmap, max_release_date=args.max_release_date)
    qm_cache = (
        _build_qm_enc_cache(policy, pairs, device, cat_sites_map, need_cat_sites=(cat_pin_prob > 0.0))
        if lambda_qm > 0.0
        else {}
    )

    ad_params = [p for p in policy.adapter_parameters() if p.requires_grad]
    dec_params = [p for p in policy.decoder_parameters() if p.requires_grad]
    trainable = ad_params + dec_params
    if not trainable:
        raise ValueError("No trainable parameters remain after freeze flags")
    param_groups = []
    if ad_params:
        param_groups.append({"params": ad_params, "lr": lr_adapter, "weight_decay": float(opt_cfg["weight_decay"])})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": lr_decoder, "weight_decay": float(opt_cfg["weight_decay"])})
    optimizer = torch.optim.AdamW(param_groups)
    planned_updates = max(1, total_steps // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_updates, eta_min=1e-7)

    grpo_cfg = GRPOConfig(
        group_size=int(grpo_raw["group_size"]),
        clip_eps=float(grpo_raw["clip_eps"]),
        kl_beta=float(grpo_raw["kl_beta"]),
        sft_anchor_weight=0.0,
        v2_rounds=int(grpo_raw["v2_rounds"]),
        v2_refine_rounds=int(grpo_raw["v2_refine_rounds"]),
        v2_remask_frac=float(grpo_raw["v2_remask_frac"]),
        v2_shell_bonus=float(grpo_raw["v2_shell_bonus"]),
        eval_mask_fraction=float(grpo_raw["eval_mask_fraction"]),
    )
    qm_cfg = QMDPOConfig(
        beta=float(qm_raw["beta"]),
        kl_weight=float(qm_raw["kl_weight"]),
        pocket_only=bool(qm_raw["pocket_only"]),
        max_context_keep=float(qm_raw["max_context_keep"]),
        margin_norm=float(qm_raw["margin_norm"]),
        min_margin_weight=float(qm_raw["min_margin_weight"]),
        max_margin_weight=float(qm_raw["max_margin_weight"]),
    )

    optimizer.zero_grad(set_to_none=True)
    updates = 0
    recent = {"kl": [], "dpo": [], "sft": [], "gate_act": []}
    init_ad_gate = float(policy.adapter.gate.detach().abs().mean().item())
    grpo_pinned_steps = 0
    qm_pinned_steps = 0

    for step in range(1, total_steps + 1):
        if step % 50 == 0:
            _thermal_guard(device, int(args.thermal_max_c), int(args.thermal_cool_c))
        if not args.disable_grpo:
            row_evo = ready_evo[rng.randrange(len(ready_evo))]
            rec = load_record(Path(row_evo["npz_path"]))
            feat = structure_to_feature_dict(rec, device, num_ligand_atoms=25, include_ctx48=True)
            mask = feat["mask"]
            valid = mask.bool() & feat["chain_mask"].bool()
            wt_S = feat["S"][0]
            L = int(wt_S.shape[0])
            wt_np = wt_S.clamp(0, 19).cpu().numpy()

            with np.load(args.evo_cache_dir / f"{row_evo['key']}.npz") as z:
                vg_tab = z["vespag_v2"].astype(np.float32)
                th_tab = z["thermompnn25"].astype(np.float32)
                prosst_ss = z["prosst_ss"] if "prosst_ss" in z.files else None
                esm3_st = z["esm3_st"] if "esm3_st" in z.files else None

            pinned_pos: list[int] | None = None
            design_mask = valid
            fixed_tokens = None
            if cat_pin_prob > 0.0 and rng.random() < cat_pin_prob:
                cand_pos = cat_sites_map.get(row_evo["key"]) or _infer_metal_coord_positions(
                    rec, valid[0].detach().cpu().numpy(), wt_np
                )
                if cand_pos:
                    pin_mask = torch.zeros_like(valid)
                    pin_mask[0, cand_pos] = True
                    pin_mask = pin_mask & valid
                    if bool(pin_mask.any()) and bool((valid & (~pin_mask)).any()):
                        pinned_pos = [int(p) for p in pin_mask[0].nonzero(as_tuple=False).flatten().tolist()]
                        design_mask = valid & (~pin_mask)
                        fixed_tokens = wt_S.clamp(0, 19).unsqueeze(0)
                        grpo_pinned_steps += 1

            policy.eval()
            with torch.no_grad():
                enc_pol = policy.encode(feat)
                cands = policy.sample_v2(
                    enc_pol,
                    mask,
                    design_mask,
                    samples=grpo_cfg.group_size,
                    inside=float(grpo_raw["rollout_inside_temp"]),
                    outside=float(grpo_raw["rollout_outside_temp"]),
                    rounds=grpo_cfg.v2_rounds,
                    refine_rounds=grpo_cfg.v2_refine_rounds,
                    remask_frac=grpo_cfg.v2_remask_frac,
                    shell_bonus=grpo_cfg.v2_shell_bonus,
                    seed=seed + step,
                    fixed_tokens=fixed_tokens,
                )

            cands_np = cands.clamp(0, 19).cpu().numpy()
            pos_arange = np.arange(L)
            vg_scores = np.array([float(vg_tab[pos_arange, cands_np[g]].mean()) for g in range(grpo_cfg.group_size)])
            gates = compute_thermompnn_hinge_gates(
                cands_np,
                wt_np,
                th_tab,
                floor=float(evo_cfg["thermompnn_hinge_floor"]),
                scale=float(evo_cfg["thermompnn_hinge_scale"]),
                min_gate=float(evo_cfg["thermompnn_hinge_min_gate"]),
            )

            if online_scorer is not None:
                ca = feat["X"][0, :, 1, :].detach().cpu().numpy()
                Y_loc = feat["Y"][0].detach().cpu().numpy()
                Ym_loc = feat["Y_m"][0].detach().cpu().numpy()
                d_lig = (np.linalg.norm(ca[:, None, :] - Y_loc, axis=-1) + (1.0 - Ym_loc) * 1e6).min(axis=-1)
                pkt_bool = (d_lig <= 7.5) & (mask[0].cpu().numpy() > 0.5)
                if pkt_bool.sum() < 4:
                    pkt_bool = np.ones(L, dtype=bool)
                pr_scores, e3_scores = online_scorer.score_group_online(cands, prosst_ss, esm3_st, pkt_bool, rng_np)
                r_fit = (
                    float(evo_cfg["w_vespag"]) * rank_percentiles(vg_scores)
                    + float(evo_cfg["w_prosst"]) * rank_percentiles(pr_scores)
                    + float(evo_cfg["w_esm3"]) * rank_percentiles(e3_scores)
                )
            else:
                r_fit = rank_percentiles(vg_scores)
            rewards = (r_fit * gates).astype(np.float32)

            loss_rl, grpo_stats = grpo_loss_for_group(
                policy,
                ref_policy,
                feat,
                wt_S,
                valid[0],
                cands,
                rewards,
                grpo_cfg,
                generator=gen,
                pinned_positions=pinned_pos,
            )
            loss_sft = _general_sft_step(policy, general_pool, device, rng, gen, label_smoothing=sft_ls)
            loss_evo = loss_rl + (sft_weight * loss_sft if loss_sft is not None else 0.0)
            (loss_evo / grad_accum).backward()

            recent["kl"].append(float(grpo_stats["kl_k3"]))
            recent["sft"].append(float(loss_sft.item()) if loss_sft is not None else 0.0)
            recent["gate_act"].append(float((gates < 0.999).mean()))
        elif sft_weight > 0.0:
            loss_sft = _general_sft_step(policy, general_pool, device, rng, gen, label_smoothing=sft_ls)
            if loss_sft is not None:
                ((sft_weight * loss_sft) / grad_accum).backward()
                recent["sft"].append(float(loss_sft.item()))

        if lambda_qm > 0.0 and pair_sampler is not None and (step % interleave_every == 0):
            row_qm = pair_sampler.sample(rng)
            ce = qm_cache[row_qm["key"]]
            y_w = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row_qm["winner_seq"]]], dtype=torch.long, device=device)
            y_l = torch.tensor([[AA_TO_IDX.get(c, 20) for c in row_qm["loser_seq"]]], dtype=torch.long, device=device)
            qm_pin: list[int] | None = None
            if cat_pin_prob > 0.0 and ce["cat_positions"] and rng.random() < cat_pin_prob:
                qm_pin = ce["cat_positions"]
                qm_pinned_steps += 1
            loss_qm = compute_pocket_qm_dpo_loss(
                policy,
                ref_policy,
                tuple(t.to(device) for t in ce["static_enc"]),
                ce["mask"].to(device),
                ce["valid"].to(device),
                y_w,
                y_l,
                row_qm["shell_positions"],
                float(row_qm["dG_gain"]),
                qm_cfg,
                gen,
                X=ce["X"].to(device),
                ctx48=tuple(t.to(device) for t in ce["ctx48"]),
                pinned_positions=qm_pin,
            )
            if loss_qm is not None:
                recent["dpo"].append(float(loss_qm.item()))
                ((lambda_qm * loss_qm) / max(1, grad_accum // interleave_every)).backward()

        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(opt_cfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        if step == 1 or step % 100 == 0 or step == total_steps:
            kl_m = float(np.mean(recent["kl"][-50:])) if recent["kl"] else 0.0
            dpo_m = float(np.mean(recent["dpo"][-25:])) if recent["dpo"] else 0.0
            sft_m = float(np.mean(recent["sft"][-50:])) if recent["sft"] else 0.0
            gate_m = float(np.mean(recent["gate_act"][-50:])) * 100.0 if recent["gate_act"] else 0.0
            ad_g = float(policy.adapter.gate.detach().abs().mean().item())
            print(
                f"[V3-M5 {step:4d}/{total_steps} upd={updates:3d}] "
                f"kl={kl_m:.5f} dpo={dpo_m:.4f} "
                f"sft={sft_m:.3f} gate_act={gate_m:.1f}% "
                f"ad_gate={ad_g:.4f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    if not verify_encoder_frozen(policy, enc_snap):
        raise RuntimeError("FATAL: Official LigandMPNN encoder parameters diverged during post-training")

    ckpt_out = policy.save_checkpoint(out_dir / "v3_stage2_m5_last.pt")
    protocol = {
        "method": cfg_raw["stage"],
        "config_path": str(args.config),
        "init_stage2_ckpt": str(args.stage2_ckpt),
        "init_stage2_sha256": sha256_file(args.stage2_ckpt),
        "pairs_file": str(args.pairs_file) if args.pairs_file is not None else None,
        "pairs_file_sha256": pairs_sha256,
        "seed": seed,
        "n_pairs": len(pairs),
        "n_evo_ready": len(ready_evo),
        "disable_grpo": bool(args.disable_grpo),
        "lambda_qm": lambda_qm,
        "interleave_every": interleave_every,
        "sft_replay_weight": sft_weight,
        "lr_adapter": lr_adapter,
        "lr_decoder": lr_decoder,
        "freeze_adapter_gate": bool(args.freeze_adapter_gate),
        "freeze_adapter": bool(args.freeze_adapter),
        "cat_pin_prob": cat_pin_prob,
        "grpo_pinned_steps": grpo_pinned_steps,
        "qm_pinned_steps": qm_pinned_steps,
        "pair_sampling": args.pair_sampling,
        "modality_weights": args.modality_weights,
        "max_pairs_per_source": args.max_pairs_per_source,
        "pair_pool_summary": pair_sampler.pool_summary() if pair_sampler is not None else None,
        "pair_draw_summary": pair_sampler.draw_summary() if pair_sampler is not None else None,
        "online_modeb": online_scorer is not None,
        "total_steps": total_steps,
        "grad_accum": grad_accum,
        "updates": updates,
        "init_adapter_gate_abs_mean": round(init_ad_gate, 5),
        "final_adapter_gate_abs_mean": round(float(policy.adapter.gate.detach().abs().mean().item()), 5),
        "gate_active_frac": round(float(np.mean(recent["gate_act"])), 4) if recent["gate_act"] else 0.0,
        "mean_kl_k3": round(float(np.mean(recent["kl"])), 5) if recent["kl"] else 0.0,
        "encoder_bitwise_unchanged": True,
        "sha256": sha256_file(ckpt_out),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "smoke": args.smoke,
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"DONE -> {ckpt_out} (sha256={protocol['sha256'][:12]}..., {protocol['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
