#!/usr/bin/env python3
"""EnzyArena-grounded GRPO fine-tuning for LigandChorus (V1 & V2/V2.1) on Enzyme Dataset V2.

Uses:
- Enzyme Dataset V2 (8,487 verified PDBs, optional strata / pre-2025-08 filters) via
  reproduction/enzyme_dataset_v2/loader.py
- Automatic architecture detection for V1 (StructAwareFlowModel) and V2/V2.1 (LigandChorusV2)
- Multi-signal CompositeEnzymeReward (consensus zero-shot fitness + catalytic site
  retention + ligand-conditioned structural log-prob + hinge stability gate), supporting
  both zero-VRAM Mode-A WT-marginal caches (--wt-marginal-cache) and live HF scorers
- Exact k3 KL-regularized GRPO (ligandchorus/grpo.py) with universal SFT anchor
"""

import argparse
import copy
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ligandchorus.grpo import (
    GRPOConfig,
    build_grpo_eval_masks,
    candidate_token_logprobs,
    draw_group_candidates,
    grpo_loss_for_group,
    prepare_policy_for_grpo,
)
from ligandchorus.model import build_model
from ligandchorus.records import RecordStore, training_entries
from ligandchorus.rl_rewards import (
    CatalyticSiteReward,
    CompositeEnzymeReward,
    ESMZeroShotScorer,
    RewardWeights,
    StabilityGate,
    WTMarginalCache,
    combine_mode_b_token_advantages,
    tokens_to_sequence,
)
from ligandchorus.train import save_weights, training_features
from ligandchorus.v2_model import build_v2_model
from reproduction.enzyme_dataset_v2.loader import load_v2_enzyme_pool


def build_zero_shot_scorers(model_specs: list[str], device: str, *, fp16: bool = False) -> dict:
    dtype = torch.float16 if (fp16 and str(device).startswith("cuda")) else None
    scorers = {}
    for spec in model_specs:
        if "=" in spec:
            alias, model_id = spec.split("=", 1)
        else:
            alias = spec.split("/")[-1]
            model_id = spec
        scorer = ESMZeroShotScorer(model_id, device=device, dtype=dtype)
        scorers[alias] = scorer
    return scorers


def load_ligandchorus_checkpoint(
    weights_path: Path,
    device: torch.device,
    *,
    arch: str = "auto",
) -> tuple[torch.nn.Module, str, dict]:
    """Load a supervised V1 or V2/V2.1/V2.2 LigandChorus checkpoint with frozen encoder for GRPO."""
    raw = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw

    has_v2_keys = any(k.startswith(("vcb_mlp.", "edge_updates.")) for k in state)
    dec_indices = sorted(
        {int(m.group(1)) for k in state if (m := re.match(r"decoder_layers\.(\d+)\.", k))}
    )
    num_dec = (max(dec_indices) + 1) if dec_indices else 3

    detected = arch
    if detected == "auto":
        detected = "v2" if (has_v2_keys or num_dec != 3) else "v1"

    meta = {"arch": detected, "num_decoder_layers": num_dec}
    if detected == "v2":
        proto_path = weights_path.parent / "protocol.json"
        proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.is_file() else {}
        use_vcb = any(k.startswith("vcb_mlp.") for k in state)
        use_edge_update = any(k.startswith("edge_updates.") for k in state)
        clean_residual = (
            "vcb_gate" in state
            or any(k.startswith("edge_updates.") and k.endswith(".gate") for k in state)
            or ("self_seq_norm.weight" not in state)
        )
        decoder_dropout = float(proto.get("decoder_dropout", 0.0 if clean_residual else 0.1))
        model = build_v2_model(
            device,
            num_decoder_layers=num_dec,
            use_vcb=use_vcb,
            unfreeze_encoder=False,
            use_edge_update=use_edge_update,
            clean_residual=clean_residual,
            decoder_dropout=decoder_dropout,
            shell_cb_cutoff=float(proto.get("shell_cb_cutoff", 6.5)),
            shell_cos_min=float(proto.get("shell_cos_min", -0.1)),
            shell_ca_cutoff=5.0,
        )
        meta.update(
            {
                "use_vcb": use_vcb,
                "use_edge_update": use_edge_update,
                "clean_residual": clean_residual,
                "decoder_dropout": decoder_dropout,
            }
        )
    else:
        model = build_model(device)

    model.load_state_dict(state, strict=True)
    prepare_policy_for_grpo(model)
    return model, detected, meta


def _wait_for_gpu_cool(max_temp: int, resume_temp: int) -> None:
    """Pause training cleanly if visible CUDA GPU temperature >= max_temp until <= resume_temp."""
    if max_temp <= 0 or not torch.cuda.is_available():
        return
    import os
    import subprocess

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader", "-i", vis],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return
    if temp < max_temp:
        return
    print(f"[ThermalGuard] GPU {vis} at {temp}C >= {max_temp}C; pausing until <= {resume_temp}C", flush=True)
    while temp > resume_temp:
        time.sleep(15)
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader", "-i", vis],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            temp = int(out.splitlines()[0].strip())
        except Exception:
            break
    print(f"[ThermalGuard] GPU {vis} cooled to {temp}C; resuming", flush=True)


def extract_catalytic_positions(meta: dict) -> list[int]:
    for field in ("catalytic_positions_global", "mcsa_positions_global", "catalytic_positions"):
        vals = meta.get(field)
        if vals:
            return [int(x) for x in vals]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", type=Path, required=True, help="Path to dataset_v2.json")
    parser.add_argument("--init-weights", type=Path, required=True, help="Policy init checkpoint (.pt)")
    parser.add_argument("--ref-weights", type=Path, default=None, help="Optional frozen KL/structure ref weights (defaults to --init-weights)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for GRPO logs & checkpoint")
    parser.add_argument("--arch", choices=("auto", "v1", "v2"), default="auto")
    parser.add_argument("--strata", type=str, default="", help="Optional comma-separated strata filter")
    parser.add_argument("--max-release-date", type=str, default="", help="Optional date cap (e.g. 2025-07-31)")
    parser.add_argument("--max-residues", type=int, default=0, help="Optional target length cap (0 = no limit)")
    parser.add_argument("--wt-marginal-cache", type=Path, default=None, help="Mode-A dir of {key}.npz [L,20] tables")
    parser.add_argument("--zero-shot-models", type=str, default="", help="Optional live comma-separated alias=hf_id list (Mode-A WT-marginal)")
    parser.add_argument("--mode-b-models", type=str, default="", help="Optional online Mode-B nonlinear block-masked PLL scorers (alias=path)")
    parser.add_argument("--mode-b-blocks", type=int, default=4, help="Disjoint random mask blocks for Mode-B PLL")
    parser.add_argument("--mode-b-mask-frac", type=float, default=0.25, help="Fraction of residues masked per Mode-B block (4*0.25 = 100%% coverage)")
    parser.add_argument("--mode-b-batch-size", type=int, default=16, help="Forward micro-batch size for Mode-B PLL")
    parser.add_argument("--mode-b-fp16", action="store_true", help="Load Mode-B scorers in float16 on CUDA")
    parser.add_argument("--mode-b-token-adv", action="store_true", help="Use native Mode-B [G,L] nonlinear per-residue advantages (zero Mode-A cache needed)")
    parser.add_argument("--thermompnn-dir", type=Path, default=None, help="Optional local ThermoMPNN repo dir for online zero-cache stability gating")
    parser.add_argument("--general-manifest", type=Path, default=None, help="Optional general-protein manifest (Plan A) for Scheme-2 SFT anchor replay")
    parser.add_argument("--general-shard-root", type=Path, default=None, help="Optional shard root for --general-manifest")
    parser.add_argument("--general-sft-ratio", type=float, default=0.5, help="General-pool SFT replay ratio inside --sft-anchor [0..1]")
    parser.add_argument("--auto-base-protocol", action="store_true", help="Auto-inherit sampling temps/rounds from temperature_lock.json beside --init-weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--cosine-lr", action="store_true", help="Cosine decay lr to 10%% over training steps")
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--sft-anchor", type=float, default=0.1)
    parser.add_argument("--token-adv-weight", type=float, default=0.0, help="Hybrid per-residue advantage weight [0..1]")
    parser.add_argument("--zs-token-weight", type=float, default=0.65, help="Zero-shot weight inside per-residue advantage")
    parser.add_argument("--stab-token-weight", type=float, default=0.35, help="ThermoMPNN weight inside per-residue advantage")
    parser.add_argument("--stab-token-cap", type=float, default=0.25, help="Upper hinge cap on per-residue ThermoMPNN -ddG")
    parser.add_argument("--inside-temp", type=float, default=0.27)
    parser.add_argument("--outside-temp", type=float, default=0.41)
    parser.add_argument("--v2-rounds", type=int, default=3)
    parser.add_argument("--v2-refine-rounds", type=int, default=1)
    parser.add_argument("--v2-shell-bonus", type=float, default=0.0)
    parser.add_argument("--stability-floor", type=float, default=-0.12)
    parser.add_argument("--stability-scale", type=float, default=0.06)
    parser.add_argument("--stability-normalize", choices=("per_residue", "sum"), default="per_residue")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--saprot-structure-mode", choices=("masked_hash", "explicit_3di"), default="masked_hash")
    parser.add_argument("--max-gpu-temp", type=int, default=78, help="Thermal guard pause threshold (C); 0 disables")
    parser.add_argument("--resume-gpu-temp", type=int, default=68, help="Thermal guard resume threshold (C)")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-step end-to-end smoke check on 4 structures")
    args = parser.parse_args()

    temp_lock_loaded = None
    if args.auto_base_protocol:
        lock_path = args.init_weights.parent / "temperature_lock.json"
        if lock_path.is_file():
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            temp_lock_loaded = str(lock_path)
            cal = lock.get("calibrated") if isinstance(lock.get("calibrated"), dict) else lock
            dec = lock.get("decode_params") if isinstance(lock.get("decode_params"), dict) else lock
            for key in ("inside", "inside_temp", "inside_temperature"):
                if key in cal:
                    args.inside_temp = float(cal[key])
                    break
            for key in ("outside", "outside_temp", "outside_temperature"):
                if key in cal:
                    args.outside_temp = float(cal[key])
                    break
            for key in ("rounds", "v2_rounds"):
                if key in dec:
                    args.v2_rounds = int(dec[key])
                    break
            for key in ("refine_rounds", "v2_refine_rounds"):
                if key in dec:
                    args.v2_refine_rounds = int(dec[key])
                    break
            for key in ("shell_bonus", "v2_shell_bonus"):
                if key in dec:
                    args.v2_shell_bonus = float(dec[key])
                    break

    device = torch.device(args.device)
    strata = [s.strip() for s in args.strata.split(",") if s.strip()] or None
    max_date = args.max_release_date.strip() or None

    store, entries, labels_by_key, meta_by_key = load_v2_enzyme_pool(
        args.dataset_v2,
        strata=strata,
        max_release_date=max_date,
        verify_sha256=True,
    )
    if args.max_residues > 0:
        entries = [e for e in entries if int(e.get("residues", 0)) <= args.max_residues]

    gen_store, gen_entries = None, []
    if args.general_manifest is not None:
        gen_store = RecordStore(args.general_manifest, args.general_shard_root)
        gen_entries = training_entries(args.general_manifest, None)
        if args.max_residues > 0:
            gen_entries = [e for e in gen_entries if int(e.get("residues", 0)) <= args.max_residues]
        if not gen_entries:
            raise ValueError(f"No general-pool training entries found in {args.general_manifest}")

    if args.smoke:
        entries = sorted(entries, key=lambda r: r.get("residues", 9999))[:4]
        if gen_entries:
            gen_entries = sorted(gen_entries, key=lambda r: r.get("residues", 9999))[:4]
        steps = 4
        group_size = min(args.group_size, 4)
    else:
        steps = args.steps
        group_size = args.group_size

    torch.manual_seed(args.seed)
    np_rng = np.random.RandomState(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    policy, detected_arch, arch_meta = load_ligandchorus_checkpoint(
        args.init_weights, device, arch=args.arch
    )
    if args.ref_weights is not None:
        ref_model, _, _ = load_ligandchorus_checkpoint(args.ref_weights, device, arch=args.arch)
        ref_model.eval()
    else:
        ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    wt_cache = (
        WTMarginalCache(args.wt_marginal_cache, stability_normalize=args.stability_normalize)
        if args.wt_marginal_cache is not None
        else None
    )
    online_thermo = None
    if args.thermompnn_dir is not None:
        from reproduction.enzyarena_rl.precompute_wt_marginals import ThermoMPNNScorer

        online_thermo = ThermoMPNNScorer(args.thermompnn_dir, device=str(device))
    zs_specs = [s.strip() for s in args.zero_shot_models.split(",") if s.strip()]
    zs_scorer_objs = build_zero_shot_scorers(zs_specs, device=str(device)) if zs_specs else {}
    zs_scorers = {k: v.score_mutants_wt_marginal for k, v in zs_scorer_objs.items()}
    mode_b_specs = [s.strip() for s in args.mode_b_models.split(",") if s.strip()]
    mode_b_scorers = (
        build_zero_shot_scorers(mode_b_specs, device=str(device), fp16=args.mode_b_fp16)
        if mode_b_specs
        else {}
    )
    has_zs_signal = bool(zs_scorers) or bool(mode_b_scorers) or (wt_cache is not None)

    reward_fn = CompositeEnzymeReward(
        weights=RewardWeights(
            zero_shot_consensus=0.45 if has_zs_signal else 0.0,
            catalytic_site=0.35 if has_zs_signal else 0.55,
            ligand_structure=0.20 if has_zs_signal else 0.45,
            microenv_penalty=0.0,
        ),
        stability_gate=StabilityGate(
            floor=args.stability_floor, soft_scale=args.stability_scale, min_gate=0.1
        ),
        catalytic_reward=CatalyticSiteReward(catalytic_weight=0.7, pocket_weight=0.3),
        zero_shot_scorers=zs_scorers,
    )

    cfg = GRPOConfig(
        group_size=group_size,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        sft_anchor_weight=args.sft_anchor,
        sample_inside_temp=args.inside_temp,
        sample_outside_temp=args.outside_temp,
        v2_rounds=args.v2_rounds,
        v2_refine_rounds=args.v2_refine_rounds,
        v2_shell_bonus=args.v2_shell_bonus,
        token_adv_weight=args.token_adv_weight,
    )
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    grad_accum = max(1, int(args.grad_accum))
    total_opt_steps = max(1, (steps + grad_accum - 1) // grad_accum)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.lr * 0.1)
        if args.cosine_lr
        else None
    )

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "grpo_train.jsonl"
    protocol = {
        "kind": "enzyarena_grpo_v2",
        "arch": detected_arch,
        "arch_meta": arch_meta,
        "dataset_v2": str(args.dataset_v2),
        "init_weights": str(args.init_weights),
        "ref_weights": str(args.ref_weights) if args.ref_weights else str(args.init_weights),
        "wt_marginal_cache": str(args.wt_marginal_cache) if args.wt_marginal_cache else None,
        "pool_size": len(entries),
        "strata": strata,
        "max_release_date": max_date,
        "max_residues": args.max_residues,
        "zero_shot_models": zs_specs,
        "mode_b_models": mode_b_specs,
        "mode_b_blocks": args.mode_b_blocks,
        "mode_b_mask_frac": args.mode_b_mask_frac,
        "mode_b_token_adv": bool(args.mode_b_token_adv),
        "thermompnn_dir": str(args.thermompnn_dir) if args.thermompnn_dir else None,
        "general_manifest": str(args.general_manifest) if args.general_manifest else None,
        "general_pool_size": len(gen_entries),
        "general_sft_ratio": args.general_sft_ratio if gen_entries else 0.0,
        "temp_lock_loaded": temp_lock_loaded,
        "steps": steps,
        "group_size": group_size,
        "grpo_epochs": args.grpo_epochs,
        "grad_accum": grad_accum,
        "lr": args.lr,
        "cosine_lr": bool(args.cosine_lr),
        "kl_beta": args.kl_beta,
        "clip_eps": args.clip_eps,
        "sft_anchor": args.sft_anchor,
        "token_adv_weight": args.token_adv_weight,
        "zs_token_weight": args.zs_token_weight,
        "stab_token_weight": args.stab_token_weight,
        "stab_token_cap": args.stab_token_cap,
        "inside_temp": args.inside_temp,
        "outside_temp": args.outside_temp,
        "v2_rounds": args.v2_rounds,
        "v2_refine_rounds": args.v2_refine_rounds,
        "v2_shell_bonus": args.v2_shell_bonus,
        "seed": args.seed,
        "saprot_structure_mode": args.saprot_structure_mode,
        "max_gpu_temp": args.max_gpu_temp,
        "resume_gpu_temp": args.resume_gpu_temp,
        "planned_optimizer_updates": total_opt_steps if grad_accum > 1 else steps * args.grpo_epochs,
        "smoke": bool(args.smoke),
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    optimizer.zero_grad()
    optimizer_updates = 0
    candidate_groups_seen = 0
    candidate_sequences_seen = 0
    with log_path.open("w", encoding="utf-8") as logf:
        for step in range(1, steps + 1):
            if args.max_gpu_temp > 0 and (step == 1 or step % 5 == 0):
                _wait_for_gpu_cool(args.max_gpu_temp, args.resume_gpu_temp)
            entry = entries[int(np_rng.randint(0, len(entries)))]
            key = entry["key"]
            meta = meta_by_key[key]
            feat_cpu = training_features(store, entry, labels_by_key[key])
            feat = {k: v.to(device) if torch.is_tensor(v) else v for k, v in feat_cpu.items()}
            native = feat["S"][0]
            target_mask = feat["loss_mask"][0]
            pocket_pos = meta.get("pocket_positions_global") or []
            catalytic_pos = extract_catalytic_positions(meta)
            is_metal = meta.get("stratum") == "catalytic_metal_only"

            candidates = draw_group_candidates(
                policy,
                feat,
                native,
                target_mask,
                cfg,
                seed=args.seed + step,
                catalytic_positions=catalytic_pos or None,
            )

            pre_zs, pre_stab, full_tok_adv = None, None, None
            stab_delta_tgt = None
            pos_idx = torch.nonzero(target_mask.bool(), as_tuple=False).flatten()
            if wt_cache is not None:
                c_zs, c_stab, tok_adv_tgt = wt_cache.score_target_candidates_with_tokens(
                    key,
                    native[pos_idx],
                    candidates[:, pos_idx],
                    zs_weight=args.zs_token_weight,
                    stability_weight=args.stab_token_weight,
                    stability_cap=args.stab_token_cap,
                )
                pre_zs = c_zs or None
                pre_stab = c_stab
                if tok_adv_tgt is not None and cfg.token_adv_weight > 0.0 and not args.mode_b_token_adv:
                    full_tok_adv = torch.zeros_like(candidates, dtype=torch.float32, device=device)
                    full_tok_adv[:, pos_idx] = torch.from_numpy(tok_adv_tgt).to(device)

            if online_thermo is not None and pre_stab is None:
                stab_tbl = online_thermo.compute_stability_table(feat).astype(np.float64)
                wt_t = native[pos_idx].detach().cpu().numpy().astype(np.int64)
                cand_t = candidates[:, pos_idx].detach().cpu().numpy().astype(np.int64)
                valid_wt = (wt_t >= 0) & (wt_t < 20)
                p_arr = np.arange(len(wt_t))[None, :]
                wt_v = stab_tbl[np.arange(len(wt_t)), np.clip(wt_t, 0, 19)][None, :]
                stab_delta_tgt = np.where(
                    valid_wt[None, :] & (cand_t >= 0) & (cand_t < 20),
                    stab_tbl[p_arr, np.clip(cand_t, 0, 19)] - wt_v,
                    0.0,
                )
                raw_stab = stab_delta_tgt.sum(axis=1)
                pre_stab = (
                    raw_stab / float(max(len(wt_t), 1))
                    if args.stability_normalize == "per_residue"
                    else raw_stab
                )
            elif args.mode_b_token_adv and wt_cache is not None:
                cache_file = wt_cache.cache_dir / f"{key}.npz"
                if cache_file.is_file():
                    with np.load(cache_file) as data:
                        if wt_cache.stability_key in data and data[wt_cache.stability_key].shape == (len(pos_idx), 20):
                            stab_tbl = np.asarray(data[wt_cache.stability_key], dtype=np.float64)
                            wt_t = native[pos_idx].detach().cpu().numpy().astype(np.int64)
                            cand_t = candidates[:, pos_idx].detach().cpu().numpy().astype(np.int64)
                            valid_wt = (wt_t >= 0) & (wt_t < 20)
                            p_arr = np.arange(len(wt_t))[None, :]
                            wt_v = stab_tbl[np.arange(len(wt_t)), np.clip(wt_t, 0, 19)][None, :]
                            stab_delta_tgt = np.where(
                                valid_wt[None, :] & (cand_t >= 0) & (cand_t < 20),
                                stab_tbl[p_arr, np.clip(cand_t, 0, 19)] - wt_v,
                                0.0,
                            )

            mode_b_means = {}
            if mode_b_scorers:
                pos_list_cpu = pos_idx.detach().cpu().tolist()
                global_to_local = {gp: li for li, gp in enumerate(pos_list_cpu)}
                local_pocket = [global_to_local[p] for p in pocket_pos if p in global_to_local]
                wt_seq_tgt = tokens_to_sequence(native[pos_idx])
                cand_seqs_tgt = [tokens_to_sequence(candidates[gi, pos_idx]) for gi in range(group_size)]
                mode_b_zs = {}
                mode_b_tok_scores = {}
                mode_b_tok_masks = {}
                want_mode_b_tok = bool(args.mode_b_token_adv and cfg.token_adv_weight > 0.0)
                for m_name, m_scorer in mode_b_scorers.items():
                    out = m_scorer.score_mutants_masked_pll(
                        wt_seq_tgt,
                        cand_seqs_tgt,
                        pocket_positions=local_pocket or None,
                        num_blocks=args.mode_b_blocks,
                        mask_frac=args.mode_b_mask_frac,
                        batch_size=args.mode_b_batch_size,
                        seed=args.seed + step * 31,
                        return_per_token=want_mode_b_tok,
                    )
                    if want_mode_b_tok:
                        vals, tok_lp, tok_m = out
                        mode_b_tok_scores[m_name] = tok_lp
                        mode_b_tok_masks[m_name] = tok_m
                    else:
                        vals = out
                    mode_b_zs[m_name] = vals
                    mode_b_means[f"modeb_{m_name}_mean"] = round(float(vals.mean()), 5)
                pre_zs = mode_b_zs
                if want_mode_b_tok:
                    tok_adv_mb = combine_mode_b_token_advantages(
                        mode_b_tok_scores,
                        mode_b_tok_masks,
                        stab_delta=stab_delta_tgt,
                        zs_weight=args.zs_token_weight,
                        stability_weight=args.stab_token_weight,
                        stability_cap=args.stab_token_cap,
                    )
                    if tok_adv_mb is not None:
                        full_tok_adv = torch.zeros_like(candidates, dtype=torch.float32, device=device)
                        full_tok_adv[:, pos_idx] = torch.from_numpy(tok_adv_mb).to(device)

            if full_tok_adv is not None:
                # Add zero-mean pocket/catalytic preservation advantage at active-site positions
                for pos_list, bonus in ((pocket_pos, 0.5), (catalytic_pos, 1.0)):
                    if pos_list:
                        p_t = torch.as_tensor(pos_list, dtype=torch.long, device=device)
                        match = (candidates[:, p_t] == native[p_t].unsqueeze(0)).float()
                        full_tok_adv[:, p_t] += bonus * (match - match.mean(dim=0, keepdim=True))

            sft_replay_batch = None
            if gen_entries and cfg.sft_anchor_weight > 0.0 and args.general_sft_ratio > 0.0:
                gen_entry = gen_entries[int(np_rng.randint(0, len(gen_entries)))]
                gen_feat_cpu = training_features(gen_store, gen_entry)
                gen_feat = {k: v.to(device) if torch.is_tensor(v) else v for k, v in gen_feat_cpu.items()}
                gen_mask = gen_feat["loss_mask"][0] if "loss_mask" in gen_feat else gen_feat["mask"][0]
                sft_replay_batch = (gen_feat, gen_feat["S"][0], gen_mask)

            bundle = reward_fn.score_group(
                candidates=candidates,
                native=native,
                target_mask=target_mask,
                pocket_positions=pocket_pos,
                catalytic_positions=catalytic_pos or None,
                is_metal_site=is_metal,
                ref_model=ref_model,
                feature_dict=feat,
                precomputed_zero_shot=pre_zs,
                precomputed_stability=pre_stab,
            )

            eval_mask, context_keep = build_grpo_eval_masks(
                target_mask, group_size, cfg.eval_mask_fraction, gen
            )
            with torch.no_grad():
                old_lp = candidate_token_logprobs(
                    policy, feat, candidates, eval_mask, context_keep
                ).detach()

            last_stats = {}
            epochs_to_run = args.grpo_epochs if grad_accum == 1 else 1
            for _ in range(epochs_to_run):
                loss, last_stats = grpo_loss_for_group(
                    policy,
                    ref_model,
                    feat,
                    native,
                    target_mask,
                    candidates,
                    bundle.total,
                    cfg,
                    generator=gen,
                    old_logprobs=old_lp,
                    eval_mask=eval_mask,
                    context_keep=context_keep,
                    catalytic_positions=catalytic_pos or None,
                    token_advantages=full_tok_adv,
                    sft_replay_batch=sft_replay_batch,
                    sft_replay_ratio=args.general_sft_ratio,
                )
                (loss / float(grad_accum)).backward()
                if grad_accum == 1:
                    torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad()
                    optimizer_updates += 1
                    if scheduler is not None:
                        scheduler.step()

            if grad_accum > 1 and (step % grad_accum == 0 or step == steps):
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                optimizer_updates += 1
                if scheduler is not None:
                    scheduler.step()

            candidate_groups_seen += 1
            candidate_sequences_seen += group_size
            rec = {
                "step": step,
                "optimizer_updates": optimizer_updates,
                "candidate_groups": candidate_groups_seen,
                "candidate_sequences": candidate_sequences_seen,
                "arch": detected_arch,
                "key": key,
                "stratum": meta.get("stratum"),
                "cache_hit": bool(pre_zs or (pre_stab is not None)),
                **last_stats,
                "pocket_ret_mean": float(bundle.components["pocket_retention"].mean()),
                "gate_mean": float(bundle.gate.mean()),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            if "zs_consensus" in bundle.components:
                rec["zs_consensus_mean"] = float(bundle.components["zs_consensus"].mean())
            if "stability_raw" in bundle.components:
                rec["stab_raw_mean"] = float(bundle.components["stability_raw"].mean())
            if mode_b_means:
                rec.update(mode_b_means)
            logf.write(json.dumps(rec, separators=(",", ":")) + "\n")
            logf.flush()
            if step == 1 or step % 25 == 0 or step == steps:
                print(json.dumps(rec), flush=True)
            if not args.smoke and args.save_every > 0 and step % args.save_every == 0:
                save_weights(policy, args.out / f"grpo_step{step}.pt", replace=True)

    out_ckpt = args.out / "grpo_last.pt"
    save_weights(policy, out_ckpt, replace=True)
    print(f"Saved GRPO checkpoint ({detected_arch}) to {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
