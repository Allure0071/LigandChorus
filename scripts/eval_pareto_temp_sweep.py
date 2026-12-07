#!/usr/bin/env python3
"""Multi-temperature Diversity-vs-Quality Pareto curve sweep on EnzBench-Dev (81 enzymes + 60 non-enzymes).

Sweeps sampling temperatures across:
  - Official LigandMPNN (AR): T in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
  - LigandChorus V3-M5 (8+2, sb=-0.15): (T_pkt, T_non) sweep spanning low to high diversity
  - LigandChorus V3-M5 (3+1, sb=0.00):  (T_pkt, T_non) sweep spanning low to high diversity

Writes resumable JSON output to `<out-dir>/pareto_temp_sweep.json`.
Strictly NEVER touches sealed EnzBench-Blind.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ligandchorus.data import load_record
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.infer import infer_record
from ligandchorus.models import DecodingPreset, load_checkpoint
from ligandchorus.rl_rewards import AA_TO_IDX
from scripts.eval_enzbench_dev_3d import (
    EXTENDED_COORD_AA,
    METAL_COORD_AA,
    compute_catalytic_metal_sites,
    load_official_ar,
    load_panel_and_refs,
    sample_official_ar,
    summarize_seq_entries,
    target_chain_indices,
)


def build_sweep_grid() -> list[dict]:
    grid = []
    # Official LigandMPNN (AR) temperature curve
    for t in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        grid.append(
            {
                "id": f"ar_t{t:.2f}",
                "family": "Official LigandMPNN (AR)",
                "kind": "official_ar",
                "temperature": t,
                "label": f"Official AR (T={t:.2f})",
            }
        )
    # V3-M5 (8+2, sb=-0.15) temperature curve
    for tp, tn in ((0.12, 0.18), (0.18, 0.24), (0.26, 0.32), (0.34, 0.40), (0.44, 0.50), (0.56, 0.62)):
        grid.append(
            {
                "id": f"m5_8p2_t{tp:.2f}_{tn:.2f}",
                "family": "V3-M5 (8+2, 3.8x)",
                "kind": "v3_m5",
                "preset": DecodingPreset(f"m5_8p2_{tp:.2f}", tp, tn, 8, 2, 0.20, -0.15, True),
                "temp_pocket": tp,
                "temp_nonpocket": tn,
                "label": f"V3-M5 8+2 ({tp:.2f}/{tn:.2f})",
            }
        )
    # V3-M5 (3+1, sb=0.00) temperature curve
    for tp, tn in ((0.14, 0.20), (0.22, 0.28), (0.30, 0.36), (0.38, 0.44), (0.48, 0.54), (0.60, 0.66)):
        grid.append(
            {
                "id": f"m5_3p1_t{tp:.2f}_{tn:.2f}",
                "family": "V3-M5 (3+1, 8.8x)",
                "kind": "v3_m5",
                "preset": DecodingPreset(f"m5_3p1_{tp:.2f}", tp, tn, 3, 1, 0.20, 0.00, True),
                "temp_pocket": tp,
                "temp_nonpocket": tn,
                "label": f"V3-M5 3+1 ({tp:.2f}/{tn:.2f})",
            }
        )
    return grid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--ar-weights", type=Path, required=True)
    ap.add_argument("--m5-weights", type=Path, required=True)
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    out_path = args.out_dir / "pareto_temp_sweep.json"
    existing: dict[str, dict] = {}
    if out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for pt in prev.get("points", []):
            existing[pt["id"]] = pt
        print(f"[Pareto] Loaded {len(existing)} cached sweep points from {out_path.name}", flush=True)

    rows, refs = load_panel_and_refs(args.panel, args.references)
    cache = []
    for idx, row in enumerate(rows):
        rec = load_record(Path(row["e18_input_path"]))
        ch_idx = target_chain_indices(row, rec)
        ref = refs[row["key"]]
        native_tok = np.array([AA_TO_IDX.get(ch, 20) for ch in ref["native_sequence"]], dtype=np.int64)
        pkt_pos = [int(p) for p in ref.get("pocket_positions", [])]
        cat = (
            compute_catalytic_metal_sites(rec, ch_idx, native_tok)
            if row["group"] == "enzyme_dev"
            else {"inner_45": [], "metal_hcde": []}
        )
        cache.append((idx, row, rec, ch_idx, native_tok, pkt_pos, cat))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ar_model = None
    m5_model = None
    m5_kind = None

    grid = build_sweep_grid()
    results = []
    for sp in grid:
        pid = sp["id"]
        if pid in existing:
            results.append(existing[pid])
            continue

        t0 = time.monotonic()
        if sp["kind"] == "official_ar":
            if ar_model is None:
                ar_model = load_official_ar(args.ar_weights, device)
        else:
            if m5_model is None:
                m5_model, m5_kind = load_checkpoint(args.m5_weights, device)

        per_entry = []
        for idx, row, rec, ch_idx, native_tok, pkt_pos, cat in cache:
            seed = args.seed + idx
            if sp["kind"] == "official_ar":
                tok_full = sample_official_ar(
                    ar_model, rec, device, samples=args.seq_samples, temperature=sp["temperature"], seed=seed
                )
            else:
                tok_full = infer_record(
                    m5_model, m5_kind, rec, device, sp["preset"], samples=args.seq_samples, seed=seed
                )
            tok_sub = tok_full.detach().cpu().numpy()[:, ch_idx]
            metrics = sequence_recovery_and_diversity(tok_sub, native_tok, pkt_pos)
            inner = cat["inner_45"]
            m_sites = cat["metal_hcde"]
            per_entry.append(
                {
                    "key": row["key"],
                    "group": row["group"],
                    "modality": row.get("modality"),
                    "ec1": row.get("ec1"),
                    "family_id": row.get("family_id"),
                    "is_post_lmpnn": bool(row.get("is_post_lmpnn", False)),
                    "length": int(len(native_tok)),
                    "n_pocket": int(len(pkt_pos)),
                    "n_inner_45": int(len(inner)),
                    "n_metal_hcde": int(len(m_sites)),
                    **metrics,
                    "inner_45_recovery": round(float((tok_sub[:, inner] == native_tok[None, inner]).mean()), 5) if inner else None,
                    "metal_hcde_exact_recovery": round(float((tok_sub[:, m_sites] == native_tok[None, m_sites]).mean()), 5) if m_sites else None,
                    "metal_hcde_chem_retention": round(float(np.isin(tok_sub[:, m_sites], list(METAL_COORD_AA)).mean()), 5) if m_sites else None,
                    "metal_hcde_ext_retention": round(float(np.isin(tok_sub[:, m_sites], list(EXTENDED_COORD_AA)).mean()), 5) if m_sites else None,
                }
            )

        summary = summarize_seq_entries(per_entry, sp["label"], round(time.monotonic() - t0, 1))
        pt = {
            "id": pid,
            "family": sp["family"],
            "label": sp["label"],
            "temperature": sp.get("temperature"),
            "temp_pocket": sp.get("temp_pocket"),
            "temp_nonpocket": sp.get("temp_nonpocket"),
            "summary": summary,
        }
        results.append(pt)
        existing[pid] = pt
        out_path.write_text(
            json.dumps(
                {
                    "benchmark": "EnzBench-Dev Multi-Temperature Diversity-vs-Quality Pareto Sweep",
                    "seq_samples": args.seq_samples,
                    "points": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        e81 = summary["enz81"]
        p12 = summary["post12"]
        cat_s = summary["catalytic"]
        print(
            f"  [Pareto] {pid:22s} | enz81 pkt={e81['pocket_recovery_median']*100:5.2f}/{e81['pocket_recovery_mean']*100:5.2f}% "
            f"div={e81['pocket_diversity_mean']*100:5.2f}/{e81['chain_diversity_mean']*100:5.2f}% | "
            f"post12={p12['pocket_recovery_median']*100:5.2f}% | metal={cat_s['metal_hcde_exact_mean']*100:5.2f}% "
            f"({summary['elapsed_s']}s)",
            flush=True,
        )

    print(f"\nDONE Pareto temperature sweep ({len(results)} points) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
