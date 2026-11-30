#!/usr/bin/env python3
"""EnzyArena-grounded GRPO fine-tuning for LigandChorus on Enzyme Dataset V2.

Uses:
- Enzyme Dataset V2 (8,487 verified PDBs, optional strata / pre-2025-08 filters) via
  reproduction/enzyme_dataset_v2/loader.py
- Multi-signal CompositeEnzymeReward (consensus zero-shot fitness + catalytic site
  retention + ligand-conditioned structural log-prob + hinge stability gate)
- Exact k3 KL-regularized GRPO (ligandchorus/grpo.py) with optional SFT anchor
"""

import argparse
import copy
import json
from pathlib import Path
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
)
from ligandchorus.model import build_model
from ligandchorus.rl_rewards import (
    CatalyticSiteReward,
    CompositeEnzymeReward,
    ESMZeroShotScorer,
    RewardWeights,
    StabilityGate,
)
from ligandchorus.train import save_weights, training_features
from reproduction.enzyme_dataset_v2.loader import load_v2_enzyme_pool


def build_zero_shot_scorers(model_specs: list[str], device: str) -> dict:
    scorers = {}
    for spec in model_specs:
        if "=" in spec:
            alias, model_id = spec.split("=", 1)
        else:
            alias = spec.split("/")[-1]
            model_id = spec
        scorer = ESMZeroShotScorer(model_id, device=device)
        scorers[alias] = scorer.score_mutants_wt_marginal
    return scorers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", type=Path, required=True, help="Path to dataset_v2.json")
    parser.add_argument("--init-weights", type=Path, required=True, help="Supervised LigandChorus checkpoint (.pt)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for GRPO logs & checkpoint")
    parser.add_argument("--strata", type=str, default="", help="Optional comma-separated strata filter (e.g. organic_ligand)")
    parser.add_argument("--max-release-date", type=str, default="", help="Optional date cap (e.g. 2025-07-31)")
    parser.add_argument("--zero-shot-models", type=str, default="", help="Optional comma-separated alias=hf_model_id list")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--sft-anchor", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Fast 4-step end-to-end smoke check on 4 structures")
    args = parser.parse_args()

    device = torch.device(args.device)
    strata = [s.strip() for s in args.strata.split(",") if s.strip()] or None
    max_date = args.max_release_date.strip() or None

    store, entries, labels_by_key, meta_by_key = load_v2_enzyme_pool(
        args.dataset_v2,
        strata=strata,
        max_release_date=max_date,
        verify_sha256=True,
    )
    if args.smoke:
        # Pick 4 compact enzyme entries covering available strata for rapid verification
        entries = sorted(entries, key=lambda r: r.get("residues", 9999))[:4]
        steps = 4
        group_size = min(args.group_size, 4)
    else:
        steps = args.steps
        group_size = args.group_size

    torch.manual_seed(args.seed)
    np_rng = np.random.RandomState(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    policy = build_model(device)
    state = torch.load(args.init_weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    policy.load_state_dict(state, strict=True)
    policy.train()
    policy.ligandmpnn.eval()

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    zs_specs = [s.strip() for s in args.zero_shot_models.split(",") if s.strip()]
    zs_scorers = build_zero_shot_scorers(zs_specs, device=str(device)) if zs_specs else {}

    reward_fn = CompositeEnzymeReward(
        weights=RewardWeights(
            zero_shot_consensus=0.45 if zs_scorers else 0.0,
            catalytic_site=0.55 if not zs_scorers else 0.35,
            ligand_structure=0.45 if not zs_scorers else 0.20,
            microenv_penalty=0.0,
        ),
        stability_gate=StabilityGate(floor=-1.5, soft_scale=1.5, min_gate=0.1),
        catalytic_reward=CatalyticSiteReward(catalytic_weight=0.7, pocket_weight=0.3),
        zero_shot_scorers=zs_scorers,
    )

    cfg = GRPOConfig(
        group_size=group_size,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        sft_anchor_weight=args.sft_anchor,
    )
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "grpo_train.jsonl"
    protocol = {
        "kind": "enzyarena_grpo_v1",
        "dataset_v2": str(args.dataset_v2),
        "init_weights": str(args.init_weights),
        "pool_size": len(entries),
        "strata": strata,
        "max_release_date": max_date,
        "zero_shot_models": zs_specs,
        "steps": steps,
        "group_size": group_size,
        "grpo_epochs": args.grpo_epochs,
        "lr": args.lr,
        "kl_beta": args.kl_beta,
        "clip_eps": args.clip_eps,
        "sft_anchor": args.sft_anchor,
        "seed": args.seed,
        "smoke": bool(args.smoke),
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as logf:
        for step in range(1, steps + 1):
            entry = entries[int(np_rng.randint(0, len(entries)))]
            key = entry["key"]
            meta = meta_by_key[key]
            feat_cpu = training_features(store, entry, labels_by_key[key])
            feat = {k: v.to(device) if torch.is_tensor(v) else v for k, v in feat_cpu.items()}
            native = feat["S"][0]
            target_mask = feat["loss_mask"][0]
            pocket_pos = meta.get("pocket_positions_global") or []
            is_metal = meta.get("stratum") == "catalytic_metal_only"

            candidates = draw_group_candidates(
                policy, feat, native, target_mask, cfg, seed=args.seed + step
            )
            bundle = reward_fn.score_group(
                candidates=candidates,
                native=native,
                target_mask=target_mask,
                pocket_positions=pocket_pos,
                is_metal_site=is_metal,
                ref_model=ref_model,
                feature_dict=feat,
            )

            eval_mask, context_keep = build_grpo_eval_masks(
                target_mask, group_size, cfg.eval_mask_fraction, gen
            )
            with torch.no_grad():
                old_lp = candidate_token_logprobs(
                    policy, feat, candidates, eval_mask, context_keep
                ).detach()

            last_stats = {}
            for _ in range(args.grpo_epochs):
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
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                optimizer.step()

            rec = {
                "step": step,
                "key": key,
                "stratum": meta.get("stratum"),
                **last_stats,
                "pocket_ret_mean": float(bundle.components["pocket_retention"].mean()),
                "gate_mean": float(bundle.gate.mean()),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            logf.write(json.dumps(rec, separators=(",", ":")) + "\n")
            logf.flush()
            if step == 1 or step % 25 == 0 or step == steps:
                print(json.dumps(rec), flush=True)

    out_ckpt = args.out / "grpo_last.pt"
    save_weights(policy, out_ckpt, replace=True)
    print(f"Saved GRPO checkpoint to {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
