#!/usr/bin/env python3
"""Precompute Mode-A [L_target, 20] WT-marginal scorer tables for Enzyme Dataset V2.

Produces one compressed ``{key}.npz`` per enzyme structure under ``--out-dir``,
enabling zero-VRAM millisecond reward lookup during GRPO training. Supports
resumable runs and atomic file replacement.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ligandchorus.rl_rewards import ESMZeroShotScorer, tokens_to_sequence
from ligandchorus.train import training_features
from reproduction.enzyme_dataset_v2.loader import load_v2_enzyme_pool

DEFAULT_MODEL_MAP = {
    "esm1v": "facebook/esm1v_t33_650M_UR90S_1",
    "saprot": "westlake-repl/SaProt_650M_AF2",
    "saprot35m": "westlake-repl/SaProt_35M_AF2",
}


def parse_model_specs(spec_str: str) -> list[tuple[str, str]]:
    specs = []
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            alias, model_id = item.split("=", 1)
            specs.append((alias.strip(), model_id.strip()))
        elif item in DEFAULT_MODEL_MAP:
            specs.append((item, DEFAULT_MODEL_MAP[item]))
        else:
            specs.append((item.split("/")[-1], item))
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", type=Path, required=True, help="Path to dataset_v2.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for {key}.npz WT-marginal caches")
    parser.add_argument(
        "--models",
        type=str,
        default="esm1v,saprot",
        help="Comma-separated aliases (esm1v,saprot,saprot35m) or alias=hf_model_id",
    )
    parser.add_argument("--max-release-date", type=str, default="2025-07-31")
    parser.add_argument("--strata", type=str, default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true", help="Load HF scorer models in float16 on CUDA")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on structures (for smoke runs)")
    args = parser.parse_args()

    model_specs = parse_model_specs(args.models)
    if not model_specs:
        raise ValueError("No models specified")

    strata = [s.strip() for s in args.strata.split(",") if s.strip()] or None
    max_date = args.max_release_date.strip() or None
    store, entries, labels_by_key, _ = load_v2_enzyme_pool(
        args.dataset_v2, strata=strata, max_release_date=max_date, verify_sha256=True
    )
    if args.limit > 0:
        entries = sorted(entries, key=lambda r: r.get("residues", 9999))[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if (args.fp16 and str(args.device).startswith("cuda")) else None

    t0 = time.monotonic()
    # Run one scorer model at a time so peak VRAM never stacks multiple 650M models.
    for alias, model_id in model_specs:
        pending = []
        for entry in entries:
            out_path = args.out_dir / f"{entry['key']}.npz"
            if out_path.is_file():
                with np.load(out_path) as existing:
                    if alias in existing:
                        continue
            pending.append(entry)

        print(
            json.dumps(
                {
                    "event": "scorer_start",
                    "alias": alias,
                    "model_id": model_id,
                    "total": len(entries),
                    "pending": len(pending),
                    "device": args.device,
                }
            ),
            flush=True,
        )
        if not pending:
            continue

        scorer = ESMZeroShotScorer(model_id, device=args.device, dtype=dtype)
        for idx, entry in enumerate(pending, 1):
            key = entry["key"]
            feat = training_features(store, entry, labels_by_key[key])
            native = feat["S"][0]
            target_mask = feat["loss_mask"][0].bool()
            pos_idx = torch.nonzero(target_mask, as_tuple=False).flatten()
            wt_seq = tokens_to_sequence(native[pos_idx])

            table = scorer.compute_wt_marginal_table(wt_seq)  # [L_target, 20] float32

            out_path = args.out_dir / f"{key}.npz"
            arrays = {}
            if out_path.is_file():
                with np.load(out_path) as existing:
                    arrays.update({k: existing[k] for k in existing.files})
            arrays[alias] = table.astype(np.float16)  # ~10-40 KB per enzyme

            tmp_path = args.out_dir / f".{key}.tmp.npz"
            np.savez_compressed(tmp_path, **arrays)
            tmp_path.replace(out_path)

            if idx == 1 or idx % 100 == 0 or idx == len(pending):
                print(
                    json.dumps(
                        {
                            "event": "scorer_progress",
                            "alias": alias,
                            "done": idx,
                            "pending": len(pending),
                            "last_key": key,
                            "last_len": len(wt_seq),
                            "elapsed_s": round(time.monotonic() - t0, 1),
                        }
                    ),
                    flush=True,
                )
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "event": "precompute_done",
                "out_dir": str(args.out_dir),
                "models": [a for a, _ in model_specs],
                "structures": len(entries),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
