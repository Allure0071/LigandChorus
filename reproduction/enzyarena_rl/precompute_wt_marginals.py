#!/usr/bin/env python3
"""Precompute Mode-A [L_target, 20] WT-marginal & stability tables for Enzyme Dataset V2.

Produces one compressed ``{key}.npz`` per enzyme structure under ``--out-dir``,
enabling zero-VRAM millisecond reward lookup during GRPO training. Supports:
- Sequence / structure-token zero-shot scorers: ``esm1v``, ``saprot`` (local dir or HF ID)
- 3D backbone stability scorer: ``thermompnn`` (pure-PyTorch loader for
  ``Kuhlman-Lab/ThermoMPNN``, storing ``-ddG`` so higher = more stable)
Supports resumable runs and atomic file replacement.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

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


class ThermoMPNNScorer(nn.Module):
    """Pure-PyTorch vectorized ThermoMPNN stability scorer (higher = more stable, -ddG)."""

    def __init__(self, thermompnn_dir: Path, checkpoint_path: Path | None = None, device: str = "cpu"):
        super().__init__()
        tdir = Path(thermompnn_dir)
        if str(tdir) not in sys.path:
            sys.path.insert(0, str(tdir))
        from protein_mpnn_utils import ProteinMPNN
        from transfer_model import LightAttention

        ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else (tdir / "models" / "thermoMPNN_default.pt")
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        raw_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        sd = {k[6:] if k.startswith("model.") else k: v for k, v in raw_sd.items()}

        self.prot_mpnn = ProteinMPNN(
            ca_only=False,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=48,
            augment_eps=0.0,
        )
        self.light_attention = LightAttention(embeddings_dim=384)
        self.both_out = nn.Sequential(
            nn.ReLU(),
            nn.Linear(384, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 21),
        )
        self.ddg_out = nn.Linear(1, 1)
        self.load_state_dict(sd, strict=True)
        self.device = torch.device(device)
        self.to(self.device).eval()

    @torch.inference_mode()
    def compute_stability_table(self, feat: dict) -> np.ndarray:
        """Return [L_target, 20] float32 -ddG table (higher = more stable, WT = 0.0)."""
        X = feat["X"].to(self.device, dtype=torch.float32)           # [1, L, 4, 3]
        S = feat["S"].to(self.device, dtype=torch.long)              # [1, L]
        mask = feat["mask"].to(self.device, dtype=torch.float32)     # [1, L]
        chain_labels = feat["chain_labels"].to(self.device, dtype=torch.long)  # [1, L]
        target_mask = feat["loss_mask"][0].bool()

        cl = chain_labels[0].detach().cpu().tolist()
        res_idx = []
        offset = 0
        prev = None
        for idx, c in enumerate(cl):
            if prev is not None and c != prev:
                offset += 100
            res_idx.append(offset + idx)
            prev = c
        residue_idx = torch.tensor([res_idx], dtype=torch.long, device=self.device)
        chain_enc = chain_labels + 1
        chain_M = mask.clone()

        all_mpnn_hid, mpnn_embed, _ = self.prot_mpnn(X, S, mask, chain_M, residue_idx, chain_enc, None)
        mpnn_hid = torch.cat(all_mpnn_hid[:2], dim=-1)  # [1, L, 256]
        lin_in = torch.cat([mpnn_hid[0], mpnn_embed[0]], dim=-1)  # [L, 384]

        la_out = self.light_attention(lin_in.unsqueeze(-1), mask)  # [L, 384]
        if la_out.ndim == 1:
            la_out = la_out.unsqueeze(0)
        both = self.both_out(la_out).unsqueeze(-1)  # [L, 21, 1]
        ddg_raw = self.ddg_out(both).squeeze(-1)    # [L, 21]

        L = X.shape[1]
        wt_idx = S[0].clamp(0, 20)
        wt_val = ddg_raw[torch.arange(L, device=self.device), wt_idx].unsqueeze(-1)
        neg_ddg = -(ddg_raw - wt_val)[:, :20]       # [L, 20], higher = more stable
        pos_idx = torch.nonzero(target_mask, as_tuple=False).flatten().to(self.device)
        return neg_ddg[pos_idx].detach().cpu().numpy().astype(np.float32)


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


def save_table_atomic(out_path: Path, alias: str, table: np.ndarray) -> None:
    arrays = {}
    if out_path.is_file():
        with np.load(out_path) as existing:
            arrays.update({k: existing[k] for k in existing.files})
    arrays[alias] = table.astype(np.float16)
    tmp_path = out_path.parent / f".{out_path.stem}.tmp.npz"
    np.savez_compressed(tmp_path, **arrays)
    tmp_path.replace(out_path)


def pending_entries(entries: list[dict], out_dir: Path, alias: str) -> list[dict]:
    pending = []
    for entry in entries:
        out_path = out_dir / f"{entry['key']}.npz"
        if out_path.is_file():
            with np.load(out_path) as existing:
                if alias in existing:
                    continue
        pending.append(entry)
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", type=Path, required=True, help="Path to dataset_v2.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for {key}.npz WT-marginal caches")
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated aliases (esm1v,saprot) or alias=/local/path/or/hf_id",
    )
    parser.add_argument(
        "--thermompnn-dir",
        type=Path,
        default=None,
        help="Optional local path to ThermoMPNN directory (computes 'thermompnn' -ddG stability tables)",
    )
    parser.add_argument("--max-release-date", type=str, default="2025-07-31")
    parser.add_argument("--strata", type=str, default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true", help="Load HF scorer models in float16 on CUDA")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on structures (for smoke runs)")
    args = parser.parse_args()

    model_specs = parse_model_specs(args.models) if args.models.strip() else []
    if not model_specs and args.thermompnn_dir is None:
        raise ValueError("Specify at least one of --models or --thermompnn-dir")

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

    # 1. Optional ThermoMPNN 3D backbone stability precomputation (super fast, ~30-60s for 7,741 enzymes)
    if args.thermompnn_dir is not None:
        todo = pending_entries(entries, args.out_dir, "thermompnn")
        print(
            json.dumps(
                {
                    "event": "scorer_start",
                    "alias": "thermompnn",
                    "source": str(args.thermompnn_dir),
                    "total": len(entries),
                    "pending": len(todo),
                    "device": args.device,
                }
            ),
            flush=True,
        )
        if todo:
            tm_scorer = ThermoMPNNScorer(args.thermompnn_dir, device=args.device)
            for idx, entry in enumerate(todo, 1):
                key = entry["key"]
                feat = training_features(store, entry, labels_by_key[key])
                table = tm_scorer.compute_stability_table(feat)
                save_table_atomic(args.out_dir / f"{key}.npz", "thermompnn", table)
                if idx == 1 or idx % 250 == 0 or idx == len(todo):
                    print(
                        json.dumps(
                            {
                                "event": "scorer_progress",
                                "alias": "thermompnn",
                                "done": idx,
                                "pending": len(todo),
                                "last_key": key,
                                "last_len": int(table.shape[0]),
                                "elapsed_s": round(time.monotonic() - t0, 1),
                            }
                        ),
                        flush=True,
                    )
            del tm_scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 2. Sequence / structure-token zero-shot models (run one at a time to keep VRAM low)
    for alias, model_id in model_specs:
        todo = pending_entries(entries, args.out_dir, alias)
        print(
            json.dumps(
                {
                    "event": "scorer_start",
                    "alias": alias,
                    "model_id": model_id,
                    "total": len(entries),
                    "pending": len(todo),
                    "device": args.device,
                }
            ),
            flush=True,
        )
        if not todo:
            continue

        scorer = ESMZeroShotScorer(model_id, device=args.device, dtype=dtype)
        for idx, entry in enumerate(todo, 1):
            key = entry["key"]
            feat = training_features(store, entry, labels_by_key[key])
            native = feat["S"][0]
            target_mask = feat["loss_mask"][0].bool()
            pos_idx = torch.nonzero(target_mask, as_tuple=False).flatten()
            wt_seq = tokens_to_sequence(native[pos_idx])

            table = scorer.compute_wt_marginal_table(wt_seq)
            save_table_atomic(args.out_dir / f"{key}.npz", alias, table)

            if idx == 1 or idx % 100 == 0 or idx == len(todo):
                print(
                    json.dumps(
                        {
                            "event": "scorer_progress",
                            "alias": alias,
                            "done": idx,
                            "pending": len(todo),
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

    completed_scorers = (["thermompnn"] if args.thermompnn_dir else []) + [a for a, _ in model_specs]
    print(
        json.dumps(
            {
                "event": "precompute_done",
                "out_dir": str(args.out_dir),
                "models": completed_scorers,
                "structures": len(entries),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
