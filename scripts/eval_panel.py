#!/usr/bin/env python3
"""Path-agnostic panel evaluation & latency benchmark runner for LigandChorus V1/V2/V3/M5.

Supports both simple panels (`key`, `npz_path`, optional `pocket_positions`) and multi-chain
blinded benchmark panels such as `EnzBench-Dev` (`e18_input_path`, `alignment_path`,
`--references`, `group`, `is_post_lmpnn`) and `val_v3` (`npz_relpath`, `--data-root`,
`target_chain_labels`, `pocket_positions_global`).
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from ligandchorus.data import load_record
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.infer import infer_record, resolve_decoding_config
from ligandchorus.models import BUILTIN_PRESETS, load_checkpoint, sha256_file
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence


def _resolve_npz_path(row: dict, panel_dir: Path, data_root: Path | None) -> Path:
    raw = row.get("npz_path") or row.get("e18_input_path") or row.get("npz_relpath")
    if not raw:
        raise KeyError(f"Panel row '{row.get('key')}' missing npz_path / e18_input_path / npz_relpath")
    path = Path(raw)
    if path.is_absolute():
        return path
    return (data_root if data_root is not None else panel_dir) / path


def _extract_target_view(
    row: dict,
    record: dict,
    tok_np: np.ndarray,
    ref: dict | None,
) -> tuple[np.ndarray, np.ndarray, list[int] | None]:
    """Slice sampled tokens & native sequence to the supervised target chain."""
    chain_labels = np.asarray(record["chain_labels"], dtype=np.int64)
    if "alignment_path" in row and row["alignment_path"]:
        mapping = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        ch_idx = np.flatnonzero(chain_labels == cl)
        tok_sub = tok_np[:, ch_idx]
    elif "target_chain_labels" in row and row["target_chain_labels"]:
        allowed = set(int(c) for c in row["target_chain_labels"])
        ch_idx = np.flatnonzero(np.isin(chain_labels, list(allowed)))
        tok_sub = tok_np[:, ch_idx]
    else:
        ch_idx = None
        tok_sub = tok_np

    if ref is not None and "native_sequence" in ref:
        native = np.array([AA_TO_IDX.get(ch, 20) for ch in ref["native_sequence"]], dtype=np.int64)
        pocket_pos = ref.get("pocket_positions")
    else:
        native_full = np.asarray(record["S"], dtype=np.int64)
        native = native_full[ch_idx] if ch_idx is not None else native_full
        if "pocket_positions" in row:
            pocket_pos = row["pocket_positions"]
        elif "pocket_positions_global" in row and ch_idx is not None:
            pos_map = {int(g): i for i, g in enumerate(ch_idx.tolist())}
            pocket_pos = [pos_map[int(p)] for p in row["pocket_positions_global"] if int(p) in pos_map]
        else:
            pocket_pos = row.get("pocket_positions_global")
    return tok_sub, native, pocket_pos


def _aggregate_subset(entries: list[dict]) -> dict[str, dict[str, float]]:
    out = {}
    for metric_key in ("chain_recovery", "chain_diversity", "pocket_recovery", "pocket_diversity", "latency_ms"):
        vals = [e[metric_key] for e in entries if metric_key in e]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[metric_key] = {"mean": round(float(arr.mean()), 4), "median": round(float(np.median(arr)), 4)}
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True, help="JSONL panel file")
    ap.add_argument("--references", type=Path, default=None, help="Optional JSONL references (native_sequence + pocket_positions)")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional base directory for relative npz paths")
    ap.add_argument("--group", default=None, help="Optional filter matching row['group']")
    ap.add_argument("--weights", type=Path, required=True, help="LigandChorus checkpoint (.pt)")
    ap.add_argument("--output", type=Path, required=True, help="Summary JSON report path")
    ap.add_argument("--save-predictions", type=Path, default=None, help="Optional JSONL sampled sequences output")
    ap.add_argument("--preset", default=None, help=f"Decoding preset ({', '.join(sorted(BUILTIN_PRESETS))})")
    ap.add_argument("--preset-config", type=Path, default=None, help="Optional JSON decoding presets file")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inside-temperature", type=float, default=None)
    ap.add_argument("--outside-temperature", type=float, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--refine-rounds", type=int, default=None)
    ap.add_argument("--shell-bonus", type=float, default=None)
    bf16_grp = ap.add_mutually_exclusive_group()
    bf16_grp.add_argument("--bf16", dest="bf16", action="store_true", default=None)
    bf16_grp.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of panel entries")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)
    model, kind = load_checkpoint(args.weights, device)
    preset = resolve_decoding_config(
        kind,
        args.preset,
        args.preset_config,
        inside=args.inside_temperature,
        outside=args.outside_temperature,
        rounds=args.rounds,
        refine_rounds=args.refine_rounds,
        shell_bonus=args.shell_bonus,
        use_bf16=args.bf16,
    )

    panel_dir = args.panel.resolve().parent
    rows = [json.loads(ln) for ln in args.panel.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.group is not None:
        rows = [r for r in rows if r.get("group") == args.group]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"Empty panel after filtering: {args.panel}")

    refs = (
        {
            r["key"]: r
            for r in (json.loads(ln) for ln in args.references.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        if args.references is not None
        else {}
    )

    # Single warmup run on CUDA for accurate latency measurements
    if device.type == "cuda":
        w_rec = load_record(_resolve_npz_path(rows[0], panel_dir, args.data_root))
        _ = infer_record(model, kind, w_rec, device, preset, samples=args.samples, steps=args.steps, seed=args.seed)
        torch.cuda.synchronize(device)

    per_entry = []
    pred_lines = []
    for idx, row in enumerate(rows):
        record = load_record(_resolve_npz_path(row, panel_dir, args.data_root))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        tokens = infer_record(
            model, kind, record, device, preset, samples=args.samples, steps=args.steps, seed=args.seed + idx
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        tok_sub, native, pocket_pos = _extract_target_view(row, record, tokens.cpu().numpy(), refs.get(row["key"]))
        metrics = sequence_recovery_and_diversity(tok_sub, native, pocket_positions=pocket_pos)
        entry_out = {
            "key": row["key"],
            "length": int(native.shape[0]),
            "latency_ms": round(elapsed_ms, 2),
            **metrics,
        }
        if "group" in row:
            entry_out["group"] = row["group"]
        if "is_post_lmpnn" in row:
            entry_out["is_post_lmpnn"] = bool(row["is_post_lmpnn"])
        per_entry.append(entry_out)

        if args.save_predictions is not None:
            pred_lines.append(
                json.dumps(
                    {
                        "key": row["key"],
                        "sequences": [tokens_to_sequence(seq) for seq in tok_sub],
                    }
                )
            )

    subgroups = {}
    groups_present = sorted({e["group"] for e in per_entry if "group" in e})
    for g in groups_present:
        sub = [e for e in per_entry if e.get("group") == g]
        subgroups[g] = {"n": len(sub), **_aggregate_subset(sub)}
    post_enz = [e for e in per_entry if e.get("group") == "enzyme_dev" and e.get("is_post_lmpnn")]
    if post_enz:
        subgroups["enzyme_dev_post_lmpnn"] = {"n": len(post_enz), **_aggregate_subset(post_enz)}

    report = {
        "checkpoint": str(args.weights),
        "checkpoint_sha256": sha256_file(args.weights),
        "model_kind": kind,
        "preset": asdict(preset),
        "device": str(device),
        "samples": args.samples,
        "num_structures": len(per_entry),
        "summary": _aggregate_subset(per_entry),
        "subgroups": subgroups,
        "per_structure": per_entry,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.save_predictions is not None:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        args.save_predictions.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    s = report["summary"]
    pkt_str = f" | pkt_rec={s['pocket_recovery']['median']:.4f}" if "pocket_recovery" in s else ""
    print(
        f"[{kind} | {preset.name}] n={len(per_entry)} | "
        f"chain_rec={s['chain_recovery']['mean']:.4f}{pkt_str} | "
        f"latency_mean/med={s['latency_ms']['mean']:.1f}/{s['latency_ms']['median']:.1f}ms -> {args.output}"
    )


if __name__ == "__main__":
    main()
