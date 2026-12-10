#!/usr/bin/env python3
"""Fast 15-second Road B-1 sequence comparison (locked & unlocked, K=10) on EnzBench-Dev (35) + EnzBench-CatInpaint (48)
for Stage 2 / NoAdapter / Probe 1 (Gate Release) / Probe 2 (CatPin) checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path("/data_raid2/yxhuang/LigandChorus_v3")
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_road_b1_inpainting import build_road_b1_cache, sample_v3_inpaint, score_inpainting_tokens
from ligandchorus.infer import infer_record
from ligandchorus.models import load_checkpoint, load_decoding_presets


def eval_ckpt_on_panel(ckpt_path: Path, panel: Path, refs: Path, manifest: Path, device: torch.device, seed: int = 20261209):
    cache, _ = build_road_b1_cache(panel, refs, manifest, second_shell_cutoff=6.5)
    presets = load_decoding_presets(REPO_ROOT / "configs/decoding_presets.json")
    preset = presets["v3_m5_strict_3p1"]
    model, kind = load_checkpoint(ckpt_path, device)
    out = {}
    for mode in ("unlocked", "locked"):
        sec_r, sec_p, upkt_r, uchn_r = [], [], [], []
        t0 = time.monotonic()
        for item in cache:
            s = seed + item["idx"]
            tok_full = sample_v3_inpaint(
                model, kind, item["rec"], device,
                full_fixed_positions=item["full_fixed"] if mode == "locked" else [],
                fixed_token_map=item["fixed_tok_map"] if mode == "locked" else {},
                preset=preset, samples=10, seed=s,
            )
            tok_sub = tok_full[:, item["ch_idx"]].detach().cpu().numpy()
            m = score_inpainting_tokens(tok_sub, item["native_tok"], item["anchor"], require_locked=(mode == "locked"))
            if m["second_shell_recovery"] is not None:
                sec_r.append(m["second_shell_recovery"])
            if m["second_shell_polar_retention"] is not None:
                sec_p.append(m["second_shell_polar_retention"])
            if m["unfixed_pocket_recovery"] is not None:
                upkt_r.append(m["unfixed_pocket_recovery"])
            if m["unfixed_chain_recovery"] is not None:
                uchn_r.append(m["unfixed_chain_recovery"])
        out[mode] = {
            "n": len(cache),
            "elapsed_s": round(time.monotonic() - t0, 1),
            "second_shell_rec": round(float(np.mean(sec_r)) * 100, 2),
            "second_shell_polar": round(float(np.mean(sec_p)) * 100, 2),
            "unfixed_pocket_rec": round(float(np.mean(upkt_r)) * 100, 2),
            "unfixed_chain_rec": round(float(np.mean(uchn_r)) * 100, 2),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "enzbench_dev_35": eval_ckpt_on_panel(
            args.ckpt,
            Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl"),
            Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_references.jsonl"),
            Path("/data_raid2/yxhuang/road_b1_inpainting_20261208/road_b1_anchors_manifest.json"),
            device,
        ),
        "enzbench_catinpaint_48": eval_ckpt_on_panel(
            args.ckpt,
            Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_panel.jsonl"),
            Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_references.jsonl"),
            Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_anchors_manifest.json"),
            device,
        ),
    }
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
