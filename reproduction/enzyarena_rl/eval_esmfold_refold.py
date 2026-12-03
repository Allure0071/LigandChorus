#!/usr/bin/env python3
"""Independent 3D refolding verification (ESMFold) for LigandChorus Base vs RL models.

Generates paired sequences on the 128-enzyme validation panel using the exact same
sampling seeds and locked/diversity-matched temperatures as eval_rl_vs_base.py, then
folds each sequence independently with ESMFold to measure:
  - pLDDT (full-chain and active-site pocket, 0-100 scale)
  - scTM (exact TM-align score normalized to native target chain)
  - scRMSD (index-matched full-chain C-alpha Kabsch RMSD, Angstrom)
  - pocket_RMSD_global (pocket C-alpha RMSD under full-chain Kabsch alignment, Angstrom)
  - pocket_RMSD_local (pocket-only C-alpha Kabsch RMSD, Angstrom)
  - foldability pass rates (scTM >= 0.80, scRMSD <= 2.0 A, pocket_RMSD_global <= 2.0 A, strict all)

Supports incremental JSONL checkpointing per enzyme so interrupted runs resume cleanly.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch
import tmtools
from transformers import AutoTokenizer, EsmForProteinFolding

REPO = Path(__file__).resolve().parents[2]
PEER = REPO / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from ligandchorus.records import RecordStore, manifest_entries, targeted_training_entries
from ligandchorus.rl_rewards import tokens_to_sequence
from ligandchorus.validation import load_validation
from reproduction.enzyarena_rl.eval_rl_vs_base import sample_case
from reproduction.enzyarena_rl.train_grpo import load_ligandchorus_checkpoint


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Superimpose [N, 3] mobile coordinates onto [N, 3] target coordinates."""
    m_mean = mobile.mean(axis=0, keepdims=True)
    t_mean = target.mean(axis=0, keepdims=True)
    m0 = mobile - m_mean
    t0 = target - t_mean
    cov = m0.T @ t0
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    diag = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    rot = vt.T @ diag @ u.T
    return (m0 @ rot.T) + t_mean


def score_fold_vs_native(
    pred_ca: np.ndarray,
    plddt: np.ndarray,
    native_ca: np.ndarray,
    cand_seq: str,
    wt_seq: str,
    local_pocket: list[int],
) -> dict[str, float]:
    """Compute scTM, scRMSD, global/local pocket RMSD, and pLDDT against native CA."""
    pred_f64 = pred_ca.astype(np.float64)
    nat_f64 = native_ca.astype(np.float64)
    aligned = kabsch_align(pred_f64, nat_f64)
    sq_err = np.sum((aligned - nat_f64) ** 2, axis=-1)
    sc_rmsd = float(np.sqrt(np.mean(sq_err)))

    p_idx = np.asarray(local_pocket, dtype=np.int64)
    pkt_rmsd_global = float(np.sqrt(np.mean(sq_err[p_idx])))
    if p_idx.size >= 3:
        pkt_aligned = kabsch_align(pred_f64[p_idx], nat_f64[p_idx])
        pkt_rmsd_local = float(np.sqrt(np.mean(np.sum((pkt_aligned - nat_f64[p_idx]) ** 2, axis=-1))))
    else:
        pkt_rmsd_local = pkt_rmsd_global

    tm_res = tmtools.tm_align(pred_f64, nat_f64, cand_seq, wt_seq)
    sc_tm = float(tm_res.tm_norm_chain2)

    scale = 100.0 if float(plddt.max()) <= 1.5 else 1.0
    plddt_100 = plddt.astype(np.float64) * scale
    chain_plddt = float(plddt_100.mean())
    pocket_plddt = float(plddt_100[p_idx].mean())

    return {
        "scTM": sc_tm,
        "scRMSD": sc_rmsd,
        "pocket_RMSD_global": pkt_rmsd_global,
        "pocket_RMSD_local": pkt_rmsd_local,
        "pLDDT": chain_plddt,
        "pocket_pLDDT": pocket_plddt,
        "pass_scTM_080": float(sc_tm >= 0.80),
        "pass_scRMSD_2A": float(sc_rmsd <= 2.0),
        "pass_pocket_2A": float(pkt_rmsd_global <= 2.0),
        "pass_all_strict": float(sc_tm >= 0.80 and sc_rmsd <= 2.0 and pkt_rmsd_global <= 2.0 and chain_plddt >= 80.0),
    }


def parse_model_spec(spec: str) -> dict:
    """Parse NAME=PATH:INSIDE:OUTSIDE."""
    name, rest = spec.split("=", 1)
    path_str, inside_s, outside_s = rest.rsplit(":", 2)
    return {
        "name": name.strip(),
        "weights": Path(path_str.strip()),
        "inside": float(inside_s),
        "outside": float(outside_s),
    }


@torch.inference_mode()
def fold_sequence(model, tokenizer, seq: str, device: torch.device, base_chunk_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Fold a single sequence with ESMFold and return (CA [L, 3], pLDDT [L])."""
    model.trunk.set_chunk_size(32 if len(seq) > 550 else base_chunk_size)
    inputs = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs)
    pos = out.positions[-1, 0, :, 1, :].float().cpu().numpy()
    plddt = out.plddt[0, :, 1].float().cpu().numpy()
    if len(seq) > 550 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pos, plddt


def aggregate_report(per_case: list[dict], model_names: list[str], baseline_name: str) -> dict:
    metrics = [
        "scTM", "scRMSD", "pocket_RMSD_global", "pocket_RMSD_local",
        "pLDDT", "pocket_pLDDT",
        "pass_scTM_080", "pass_scRMSD_2A", "pass_pocket_2A", "pass_all_strict",
    ]
    lower_is_better = {"scRMSD", "pocket_RMSD_global", "pocket_RMSD_local"}
    summary = {}
    for name in model_names:
        summary[name] = {}
        for m in metrics:
            vals = [row["models"][name]["mean"][m] for row in per_case]
            entry = {
                "mean": round(mean(vals), 5),
                "median": round(median(vals), 5),
            }
            if name != baseline_name and baseline_name in per_case[0]["models"]:
                b_vals = [row["models"][baseline_name]["mean"][m] for row in per_case]
                diffs = [v - b for v, b in zip(vals, b_vals)]
                entry["delta_vs_base_mean"] = round(mean(diffs), 5)
                entry["delta_vs_base_median"] = round(median(diffs), 5)
                if m in lower_is_better:
                    wins = sum(1 for d in diffs if d < 0.0)
                    ties = sum(1 for d in diffs if d == 0.0)
                else:
                    wins = sum(1 for d in diffs if d > 0.0)
                    ties = sum(1 for d in diffs if d == 0.0)
                entry["win_rate_vs_base"] = round(wins / len(diffs), 4)
                entry["tie_rate_vs_base"] = round(ties / len(diffs), 4)
            summary[name][m] = entry
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-plana", type=Path, required=True)
    ap.add_argument("--shard-root", type=Path, default=None)
    ap.add_argument("--esmfold-dir", type=Path, required=True)
    ap.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as NAME=WEIGHTS_PATH:INSIDE_TEMP:OUTSIDE_TEMP (repeatable; first is baseline)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Final summary JSON path")
    ap.add_argument("--jsonl-out", type=Path, default=None, help="Incremental per-enzyme JSONL (defaults next to --out)")
    ap.add_argument("--samples", type=int, default=10, help="Total sequences sampled per enzyme (for seed parity)")
    ap.add_argument("--fold-k", type=int, default=3, help="Number of sampled candidates to fold per model per enzyme")
    ap.add_argument("--fold-native", action="store_true", help="Also fold native WT sequence as foldability ceiling")
    ap.add_argument("--v2-rounds", type=int, default=3)
    ap.add_argument("--v2-refine-rounds", type=int, default=1)
    ap.add_argument("--v2-shell-bonus", type=float, default=0.0)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=800, help="Skip target chains longer than max-len (0=no limit)")
    ap.add_argument("--start-idx", type=int, default=0, help="Inclusive validation slice start index")
    ap.add_argument("--end-idx", type=int, default=0, help="Exclusive validation slice end index (0=all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model_specs = [parse_model_spec(s) for s in args.model]
    baseline_name = model_specs[0]["name"]
    all_names = (["native_wt"] if args.fold_native else []) + [s["name"] for s in model_specs]

    jsonl_path = args.jsonl_out or args.out.with_suffix(".per_case.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    ds_dir = args.dataset_plana.resolve()
    ds_meta = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    enzyme_combined = ds_dir / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = ds_dir / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = ds_dir / ds_meta["partitions"]["validation"]["targets"]
    shard_root = (
        args.shard_root.resolve()
        if args.shard_root is not None
        else Path(ds_meta["shared_readonly_assets"]["training_shard_root"])
    )

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, shard_root)
    val_keys = [row["key"] for row in manifest_entries(val_panel)]
    cases = load_validation(val_panel, enzyme_combined, store, entries)
    if args.limit > 0:
        cases = cases[: args.limit]
        val_keys = val_keys[: args.limit]
    slice_start = max(0, args.start_idx)
    slice_end = len(cases) if args.end_idx <= 0 else min(len(cases), args.end_idx)

    # Resume check
    done_by_key = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_key[rec["key"]] = rec
        print(f"Resuming: loaded {len(done_by_key)} completed enzymes from {jsonl_path}", flush=True)

    # Step 1: Sample sequences for all models sequentially (low VRAM & exact seed parity)
    t0 = time.monotonic()
    case_bank = []
    skipped_len = []
    for i in range(slice_start, slice_end):
        case = cases[i]
        cm = case.chain_mask[0]
        pos_idx = torch.nonzero(cm.bool(), as_tuple=False).flatten()
        L = int(pos_idx.numel())
        if args.max_len > 0 and L > args.max_len:
            skipped_len.append({"key": val_keys[i], "length": L})
            continue
        pos_list = pos_idx.tolist()
        g2l = {gp: li for li, gp in enumerate(pos_list)}
        local_pocket = [g2l[int(p)] for p in case.pocket_positions.tolist() if int(p) in g2l]
        wt_tok = case.features["S"][0, pos_idx].numpy()
        native_ca = case.features["X"][0, pos_idx, 1, :].numpy().astype(np.float32)
        case_bank.append({
            "orig_idx": i,
            "key": val_keys[i],
            "length": L,
            "wt_seq": tokens_to_sequence(wt_tok),
            "native_ca": native_ca,
            "local_pocket": local_pocket,
            "pos_idx": pos_idx,
            "case": case,
            "seqs": {},
        })

    print(
        f"Loaded {len(case_bank)} target enzymes (skipped {len(skipped_len)} > {args.max_len} aa); "
        f"length min/med/max = {min(r['length'] for r in case_bank)}/"
        f"{int(median(r['length'] for r in case_bank))}/{max(r['length'] for r in case_bank)}",
        flush=True,
    )

    pending = [r for r in case_bank if r["key"] not in done_by_key]
    if pending:
        for spec in model_specs:
            model, arch, _ = load_ligandchorus_checkpoint(spec["weights"], device)
            model.eval()
            for r in pending:
                f = {k: v.to(device) if torch.is_tensor(v) else v for k, v in r["case"].features.items()}
                toks = sample_case(
                    model,
                    arch,
                    f,
                    samples=args.samples,
                    inside=spec["inside"],
                    outside=spec["outside"],
                    seed=args.seed + r["orig_idx"],
                    v2_rounds=args.v2_rounds,
                    v2_refine=args.v2_refine_rounds,
                    v2_shell_bonus=args.v2_shell_bonus,
                )
                pos_gpu = r["pos_idx"].to(device)
                sub = toks[: args.fold_k, pos_gpu].detach().cpu().numpy()
                r["seqs"][spec["name"]] = [tokens_to_sequence(row) for row in sub]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Free raw feature tensors before loading ESMFold (respect 62 GiB host RAM)
        for r in case_bank:
            r.pop("case", None)
            r.pop("pos_idx", None)
        print(f"Sampled {len(pending)} pending enzymes across {len(model_specs)} models in {time.monotonic()-t0:.1f}s", flush=True)

        # Step 2: Load ESMFold once and fold incrementally
        t_load = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(str(args.esmfold_dir))
        esmfold = EsmForProteinFolding.from_pretrained(str(args.esmfold_dir), low_cpu_mem_usage=True)
        esmfold.esm = esmfold.esm.half()
        esmfold.trunk.set_chunk_size(args.chunk_size)
        esmfold = esmfold.to(device).eval()
        print(
            f"Loaded ESMFold in {time.monotonic()-t_load:.1f}s "
            f"(VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB, chunk_size={args.chunk_size})",
            flush=True,
        )

        with jsonl_path.open("a", encoding="utf-8") as jf:
            for idx_p, r in enumerate(pending, start=1):
                ts = time.monotonic()
                rec_models = {}
                if args.fold_native:
                    pred_ca, plddt = fold_sequence(esmfold, tokenizer, r["wt_seq"], device, args.chunk_size)
                    m_wt = score_fold_vs_native(pred_ca, plddt, r["native_ca"], r["wt_seq"], r["wt_seq"], r["local_pocket"])
                    rec_models["native_wt"] = {"mean": m_wt, "samples": [m_wt]}

                for spec in model_specs:
                    mname = spec["name"]
                    per_samp = []
                    for seq in r["seqs"][mname]:
                        pred_ca, plddt = fold_sequence(esmfold, tokenizer, seq, device, args.chunk_size)
                        per_samp.append(
                            score_fold_vs_native(pred_ca, plddt, r["native_ca"], seq, r["wt_seq"], r["local_pocket"])
                        )
                    mean_m = {k: round(mean(s[k] for s in per_samp), 5) for k in per_samp[0]}
                    rec_models[mname] = {"mean": mean_m, "samples": per_samp}

                record = {
                    "key": r["key"],
                    "orig_idx": r["orig_idx"],
                    "length": r["length"],
                    "pocket_size": len(r["local_pocket"]),
                    "models": rec_models,
                    "elapsed_s": round(time.monotonic() - ts, 2),
                }
                jf.write(json.dumps(record) + "\n")
                jf.flush()
                done_by_key[r["key"]] = record

                if idx_p == 1 or idx_p % 8 == 0 or idx_p == len(pending):
                    b_tm = record["models"][baseline_name]["mean"]["scTM"]
                    last_name = model_specs[-1]["name"]
                    l_tm = record["models"][last_name]["mean"]["scTM"]
                    print(
                        f"[{len(done_by_key)}/{len(case_bank)}] {r['key']} (L={r['length']}): "
                        f"{baseline_name} scTM={b_tm:.3f} vs {last_name} scTM={l_tm:.3f} "
                        f"({record['elapsed_s']:.1f}s, peak_VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB)",
                        flush=True,
                    )

        del esmfold
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ordered_per_case = [done_by_key[r["key"]] for r in case_bank if r["key"] in done_by_key]
    summary = aggregate_report(ordered_per_case, all_names, baseline_name)
    report = {
        "n_cases": len(ordered_per_case),
        "skipped_too_long": skipped_len,
        "samples_per_case": args.samples,
        "folded_per_model": args.fold_k,
        "fold_native": args.fold_native,
        "baseline": baseline_name,
        "models": [
            {"name": s["name"], "weights": str(s["weights"]), "temp": [s["inside"], s["outside"]]}
            for s in model_specs
        ],
        "v2_rounds": args.v2_rounds,
        "v2_refine_rounds": args.v2_refine_rounds,
        "v2_shell_bonus": args.v2_shell_bonus,
        "seed": args.seed,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "summary": summary,
        "per_case": ordered_per_case,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved ESMFold refolding report to {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
