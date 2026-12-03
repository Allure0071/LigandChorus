#!/usr/bin/env python3
"""Paired validation evaluator: GRPO RL checkpoint vs supervised LigandChorus base on 128 enzymes.

Evaluates both structural metrics (pocket/chain recovery & pairwise diversity) and
EnzyArena multi-scorer activity proxies (ESM-1v, SaProt, ThermoMPNN -ddG & floor pass rate)
on the unseen 128-enzyme validation panel under matched sampling settings and seeds.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
PEER = REPO / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.rl_rewards import (
    ESMZeroShotScorer,
    score_from_wt_marginal_table,
    tokens_to_sequence,
)
from ligandchorus.sampling import sample as sample_v1
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.precompute_wt_marginals import ThermoMPNNScorer
from reproduction.enzyarena_rl.train_grpo import load_ligandchorus_checkpoint


@torch.inference_mode()
def sample_case(model, arch: str, feat: dict, *, samples: int, inside: float, outside: float, seed: int, v2_rounds: int, v2_refine: int, v2_shell_bonus: float):
    if arch == "v2":
        enc = model.encode(feat)
        mask = feat["mask"]
        design = mask.bool() & feat["chain_mask"].bool()
        return model.sample_v2(
            enc,
            mask,
            design,
            samples=samples,
            inside=inside,
            outside=outside,
            rounds=v2_rounds,
            refine_rounds=v2_refine,
            remask_frac=0.20,
            shell_bonus=v2_shell_bonus,
            seed=seed,
        )
    return sample_v1(model, feat, samples=samples, steps=20, seed=seed, inside=inside, outside=outside)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-plana", type=Path, required=True, help="Plan A dataset dir with 128-enzyme validation panel")
    ap.add_argument("--shard-root", type=Path, default=None, help="Optional override for training_shard_root on migrated hosts")
    ap.add_argument("--base-weights", type=Path, required=True)
    ap.add_argument("--rl-weights", type=Path, required=True)
    ap.add_argument("--esm1v-dir", type=Path, default=None)
    ap.add_argument("--saprot-dir", type=Path, default=None)
    ap.add_argument("--thermompnn-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--inside", type=float, default=0.22)
    ap.add_argument("--outside", type=float, default=0.28)
    ap.add_argument("--rl-inside", type=float, default=None, help="Optional RL inside temp for diversity-matched eval")
    ap.add_argument("--rl-outside", type=float, default=None, help="Optional RL outside temp for diversity-matched eval")
    ap.add_argument("--v2-rounds", type=int, default=3)
    ap.add_argument("--v2-refine-rounds", type=int, default=1)
    ap.add_argument("--v2-shell-bonus", type=float, default=0.0)
    ap.add_argument("--mode-b-blocks", type=int, default=0, help="If >0, also compute nonlinear block-masked PLL")
    ap.add_argument("--mode-b-mask-frac", type=float, default=0.15)
    ap.add_argument("--mode-b-batch-size", type=int, default=16)
    ap.add_argument("--stability-floor", type=float, default=-0.12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rl_inside = args.inside if args.rl_inside is None else float(args.rl_inside)
    rl_outside = args.outside if args.rl_outside is None else float(args.rl_outside)

    device = torch.device(args.device)
    ds_dir = args.dataset_plana.resolve()
    ds_meta = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = ds_dir / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = ds_dir / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = ds_dir / ds_meta["partitions"]["validation"]["targets"]
    shard_root = args.shard_root.resolve() if args.shard_root is not None else Path(ds_meta["shared_readonly_assets"]["training_shard_root"])

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, shard_root)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)
    if args.limit > 0:
        cases = cases[: args.limit]
        val_keys = val_keys[: args.limit]

    base_model, base_arch, _ = load_ligandchorus_checkpoint(args.base_weights, device)
    base_model.eval()
    rl_model, rl_arch, _ = load_ligandchorus_checkpoint(args.rl_weights, device)
    rl_model.eval()

    # Step 1: Sample both models on all validation enzymes
    t0 = time.monotonic()
    pairs = torch.triu_indices(args.samples, args.samples, 1, device=device)
    case_samples = []
    for i, case in enumerate(cases):
        f = {k: v.to(device) if torch.is_tensor(v) else v for k, v in case.features.items()}
        cm = case.chain_mask[0].to(device)
        pp = case.pocket_positions.to(device)
        tok_base = sample_case(
            base_model, base_arch, f,
            samples=args.samples, inside=args.inside, outside=args.outside,
            seed=args.seed + i, v2_rounds=args.v2_rounds, v2_refine=args.v2_refine_rounds, v2_shell_bonus=args.v2_shell_bonus,
        )
        tok_rl = sample_case(
            rl_model, rl_arch, f,
            samples=args.samples, inside=rl_inside, outside=rl_outside,
            seed=args.seed + i, v2_rounds=args.v2_rounds, v2_refine=args.v2_refine_rounds, v2_shell_bonus=args.v2_shell_bonus,
        )
        m_base = val_metrics(tok_base, f["S"], cm, pp, pairs)
        m_rl = val_metrics(tok_rl, f["S"], cm, pp, pairs)
        pos_idx = torch.nonzero(cm.bool(), as_tuple=False).flatten()
        pos_list = pos_idx.detach().cpu().tolist()
        g2l = {gp: li for li, gp in enumerate(pos_list)}
        local_pocket = [g2l[int(p)] for p in pp.detach().cpu().tolist() if int(p) in g2l]
        wt_tok = f["S"][0, pos_idx].detach().cpu().numpy()
        case_samples.append({
            "key": val_keys[i],
            "wt_tok": wt_tok,
            "wt_seq": tokens_to_sequence(wt_tok),
            "local_pocket": local_pocket,
            "base_tok": tok_base[:, pos_idx].detach().cpu().numpy(),
            "rl_tok": tok_rl[:, pos_idx].detach().cpu().numpy(),
            "base_struct": m_base,
            "rl_struct": m_rl,
            "case": case,
        })

    del base_model, rl_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Score sequentially with each external scorer (zero VRAM stacking)
    dtype = torch.float16 if str(device).startswith("cuda") else None
    scorer_results = {row["key"]: {"base": {}, "rl": {}} for row in case_samples}

    if args.esm1v_dir is not None:
        sc = ESMZeroShotScorer(str(args.esm1v_dir), device=str(device), dtype=dtype)
        for idx_c, row in enumerate(case_samples):
            tbl = sc.compute_wt_marginal_table(row["wt_seq"])
            L = float(max(len(row["wt_tok"]), 1))
            scorer_results[row["key"]]["base"]["esm1v_per_res"] = float(score_from_wt_marginal_table(tbl, row["wt_tok"], row["base_tok"]).mean() / L)
            scorer_results[row["key"]]["rl"]["esm1v_per_res"] = float(score_from_wt_marginal_table(tbl, row["wt_tok"], row["rl_tok"]).mean() / L)
            if args.mode_b_blocks > 0:
                b_seqs = [tokens_to_sequence(r) for r in row["base_tok"]]
                r_seqs = [tokens_to_sequence(r) for r in row["rl_tok"]]
                comb = sc.score_mutants_masked_pll(
                    row["wt_seq"],
                    b_seqs + r_seqs,
                    pocket_positions=row["local_pocket"] or None,
                    num_blocks=args.mode_b_blocks,
                    mask_frac=args.mode_b_mask_frac,
                    batch_size=args.mode_b_batch_size,
                    seed=args.seed + idx_c * 17,
                )
                n_b = len(b_seqs)
                scorer_results[row["key"]]["base"]["esm1v_modeb_pll"] = float(comb[:n_b].mean())
                scorer_results[row["key"]]["rl"]["esm1v_modeb_pll"] = float(comb[n_b:].mean())
        del sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.saprot_dir is not None:
        sc = ESMZeroShotScorer(str(args.saprot_dir), device=str(device), dtype=dtype)
        for idx_c, row in enumerate(case_samples):
            tbl = sc.compute_wt_marginal_table(row["wt_seq"])
            L = float(max(len(row["wt_tok"]), 1))
            scorer_results[row["key"]]["base"]["saprot_per_res"] = float(score_from_wt_marginal_table(tbl, row["wt_tok"], row["base_tok"]).mean() / L)
            scorer_results[row["key"]]["rl"]["saprot_per_res"] = float(score_from_wt_marginal_table(tbl, row["wt_tok"], row["rl_tok"]).mean() / L)
            if args.mode_b_blocks > 0:
                b_seqs = [tokens_to_sequence(r) for r in row["base_tok"]]
                r_seqs = [tokens_to_sequence(r) for r in row["rl_tok"]]
                comb = sc.score_mutants_masked_pll(
                    row["wt_seq"],
                    b_seqs + r_seqs,
                    pocket_positions=row["local_pocket"] or None,
                    num_blocks=args.mode_b_blocks,
                    mask_frac=args.mode_b_mask_frac,
                    batch_size=args.mode_b_batch_size,
                    seed=args.seed + idx_c * 17,
                )
                n_b = len(b_seqs)
                scorer_results[row["key"]]["base"]["saprot_modeb_pll"] = float(comb[:n_b].mean())
                scorer_results[row["key"]]["rl"]["saprot_modeb_pll"] = float(comb[n_b:].mean())
        del sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.thermompnn_dir is not None:
        tm = ThermoMPNNScorer(args.thermompnn_dir, device=str(device))
        for row in case_samples:
            case = row["case"]
            feat_tm = {**case.features, "loss_mask": case.chain_mask}
            tbl = tm.compute_stability_table(feat_tm)
            L = float(max(len(row["wt_tok"]), 1))
            b_vals = score_from_wt_marginal_table(tbl, row["wt_tok"], row["base_tok"]) / L
            r_vals = score_from_wt_marginal_table(tbl, row["wt_tok"], row["rl_tok"]) / L
            scorer_results[row["key"]]["base"]["thermompnn_per_res"] = float(b_vals.mean())
            scorer_results[row["key"]]["rl"]["thermompnn_per_res"] = float(r_vals.mean())
            scorer_results[row["key"]]["base"]["stab_pass_rate"] = float((b_vals >= args.stability_floor).mean())
            scorer_results[row["key"]]["rl"]["stab_pass_rate"] = float((r_vals >= args.stability_floor).mean())
        del tm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Step 3: Aggregate paired comparison
    per_case = []
    for row in case_samples:
        k = row["key"]
        b = {**row["base_struct"], **scorer_results[k]["base"]}
        r = {**row["rl_struct"], **scorer_results[k]["rl"]}
        per_case.append({"key": k, "base": b, "rl": r})

    metric_names = list(per_case[0]["base"].keys())
    summary = {}
    for m in metric_names:
        b_list = [x["base"][m] for x in per_case]
        r_list = [x["rl"][m] for x in per_case]
        diffs = [rv - bv for rv, bv in zip(r_list, b_list)]
        summary[m] = {
            "base_mean": round(mean(b_list), 5),
            "rl_mean": round(mean(r_list), 5),
            "delta_mean": round(mean(diffs), 5),
            "base_median": round(median(b_list), 5),
            "rl_median": round(median(r_list), 5),
            "rl_win_rate": round(sum(1 for d in diffs if d > 0) / len(diffs), 4),
        }

    report = {
        "n_cases": len(per_case),
        "samples_per_case": args.samples,
        "base_temp": [args.inside, args.outside],
        "rl_temp": [rl_inside, rl_outside],
        "v2_rounds": args.v2_rounds,
        "v2_refine_rounds": args.v2_refine_rounds,
        "v2_shell_bonus": args.v2_shell_bonus,
        "mode_b_blocks": args.mode_b_blocks,
        "base_weights": str(args.base_weights),
        "rl_weights": str(args.rl_weights),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "summary": summary,
        "per_case": per_case,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_cases": len(per_case), "elapsed_s": report["elapsed_s"], "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
