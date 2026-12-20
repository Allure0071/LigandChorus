#!/usr/bin/env python3
"""Sequence-level formal panels for calibrated base checkpoints.

Runs the complete General-93 (93) and Non-enzyme-60 V4.1 (60, 24 families)
panels with 10 sequences per structure and the model-specific 3+1 preset
calibrated on V4.1-val.1. Blind-65 is never referenced.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(THIS_DIR), str(THIS_DIR.parent / "v4_2"), str(THIS_DIR.parents[1])]

from calibrate_base_models import DEFAULT_CONFIG, write_json, sample_with_cfg
from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint, sha256_file, verify_encoder_frozen
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence

ENCODER = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def target_indices(row: dict, rec: dict) -> np.ndarray:
    if row.get("target_chain_label") is not None:
        cl = int(row["target_chain_label"])
    else:
        align = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
        if align.get("target_chain_label") is not None:
            cl = int(align["target_chain_label"])
        else:
            cl = align["input_chain_order"].index(align["target_chain"])
    return np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)


def mean_pct(xs: list[float]) -> float:
    return round(statistics.mean(xs) * 100.0, 2) if xs else 0.0


def eval_panel(model, device, rows: list[dict], refs: dict, preset: dict, samples: int, seed_base: int, panel_name: str) -> dict:
    entries = []
    by_group = defaultdict(list)
    t0 = time.monotonic()
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            key = row["key"]
            rec = load_record(Path(row["e18_input_path"]))
            ch_idx = target_indices(row, rec)
            ref = refs[key]
            nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
            if len(ch_idx) != len(nat_tok):
                raise ValueError(f"{panel_name}/{key}: target chain indices {len(ch_idx)} != native tokens {len(nat_tok)}")
            pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
            feat = structure_to_feature_dict(rec, device, include_ctx48=True)
            enc = model.encode(feat)
            tok_full = sample_with_cfg(
                model, enc, feat["mask"], feat["mask"].bool() & feat["chain_mask"].bool(),
                samples=samples, seed=seed_base + idx, cfg=preset,
            )
            tok_sub = tok_full[:, ch_idx].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(tok_sub, nat_tok, pkt_pos)
            group = row.get("test_subset") or row.get("family_id") or row.get("group") or "all"
            by_group[str(group)].append(m)
            entries.append({
                "key": key, "pdb_id": row.get("pdb_id", key), "group": str(group),
                "family_id": row.get("family_id"), "modality": row.get("modality"),
                "length": int(len(nat_tok)), "pocket_positions_count": len(pkt_pos),
                "pocket_recovery": m["pocket_recovery"], "chain_recovery": m["chain_recovery"],
                "pocket_diversity": m["pocket_diversity"], "chain_diversity": m["chain_diversity"],
                "sequences": [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])],
            })
            if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
                print(f"    [{panel_name}] {idx+1}/{len(rows)} ({time.monotonic()-t0:.1f}s)", flush=True)
    summary = {
        "n": len(entries), "samples_per_record": samples, "seed_base": seed_base,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "pocket_recovery_mean_pct": mean_pct([e["pocket_recovery"] for e in entries]),
        "chain_recovery_mean_pct": mean_pct([e["chain_recovery"] for e in entries]),
        "pocket_diversity_mean_pct": mean_pct([e["pocket_diversity"] for e in entries]),
        "chain_diversity_mean_pct": mean_pct([e["chain_diversity"] for e in entries]),
        "by_group": {
            g: {
                "n": len(vs),
                "pocket_recovery_mean_pct": mean_pct([v["pocket_recovery"] for v in vs]),
                "chain_recovery_mean_pct": mean_pct([v["chain_recovery"] for v in vs]),
                "pocket_diversity_mean_pct": mean_pct([v["pocket_diversity"] for v in vs]),
                "chain_diversity_mean_pct": mean_pct([v["chain_diversity"] for v in vs]),
            } for g, vs in sorted(by_group.items())
        },
    }
    if panel_name == "nonenzyme60_v41":
        fam = defaultdict(list)
        for e in entries:
            fam[e["family_id"]].append(e)
        fam_means_pkt = [statistics.mean(e["pocket_recovery"] for e in vs) for vs in fam.values()]
        fam_means_chn = [statistics.mean(e["chain_recovery"] for e in vs) for vs in fam.values()]
        summary["n_families"] = len(fam)
        summary["family_macro_pocket_recovery_mean_pct"] = mean_pct(fam_means_pkt)
        summary["family_macro_chain_recovery_mean_pct"] = mean_pct(fam_means_chn)
        summary["family_sizes"] = {k: len(v) for k, v in sorted(fam.items())}
    return {"entries": entries, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--models", default="all")
    ap.add_argument("--panels", default="general93,nonenzyme60")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_root = Path(cfg["out_root"])
    protocol = cfg["protocol"]
    keys = list(cfg["models"]) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    device = torch.device("cuda:0")
    print(f"[SEQ] device={torch.cuda.get_device_name(0)} visible={__import__('os').environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    datasets = {
        "general93": (load_jsonl(Path(protocol["general93_panel"])),
                      {r["key"]: r for r in load_jsonl(Path(protocol["general93_refs"]))},
                      int(protocol["seed_general93"]), "general93"),
        "nonenzyme60": (load_jsonl(Path(protocol["nonenzyme60_panel"])),
                        {r["key"]: r for r in load_jsonl(Path(protocol["nonenzyme60_refs"]))},
                        int(protocol["seed_nonenzyme60"]), "nonenzyme60_v41"),
    }
    for key in keys:
        mcfg = cfg["models"][key]
        cal = json.loads((out_root / "calibration" / f"{key}.json").read_text(encoding="utf-8"))
        preset = cal["selected"]["cfg"]
        model, kind = load_checkpoint(Path(mcfg["ckpt"]), device)
        if not verify_encoder_frozen(model, ENCODER):
            raise RuntimeError(f"Gate-0 failed for {key}")
        for panel in panels:
            rows, refs, seed_base, panel_name = datasets[panel]
            out_dir = out_root / ("sequences_general93" if panel == "general93" else "sequences_nonenzyme60")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{key}.json"
            if out_path.is_file():
                old = json.loads(out_path.read_text(encoding="utf-8"))
                if len(old.get("entries", [])) == len(rows) and old.get("preset", {}).get("inside") == preset["inside"] and old.get("preset", {}).get("outside") == preset["outside"]:
                    print(f"[SEQ] Reusing {out_path}", flush=True)
                    continue
            print(f"[SEQ] {key} {mcfg['display_name']} panel={panel_name} n={len(rows)} preset={preset['inside']}/{preset['outside']}", flush=True)
            result = eval_panel(model, device, rows, refs, preset, int(protocol["seq_samples"]), seed_base, panel_name)
            payload = {
                "model_key": key, "display_name": mcfg["display_name"], "ckpt": mcfg["ckpt"],
                "ckpt_sha256": mcfg["sha256"], "preset": preset, "calibration_metrics": cal["selected"]["metrics"],
                **result,
            }
            write_json(out_path, payload)
            print(f"  [SEQ DONE] {key} {panel_name}: {json.dumps(result['summary'], ensure_ascii=False)}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("[SEQ] ALL REQUESTED MODELS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
