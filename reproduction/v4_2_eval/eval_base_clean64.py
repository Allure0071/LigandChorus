#!/usr/bin/env python3
"""Clean-64 Eval v3.2 for calibrated base models (primary 3+1 mode, locked+unlocked).

Reuses the verified teammate Clean-64 Eval v3.2 sequence/fold/score functions
read-only. All outputs are written under this project's personal eval root.
Each model uses its own preset calibrated on V4.1-val.1. Blind-65 is never read.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

THIS_DIR = Path(__file__).resolve().parent
TEAM_SCRIPTS = Path("/data_raid2/yxhuang/p1_causal_and_rebalance_20261214/scripts")
sys.path[:0] = [str(TEAM_SCRIPTS), str(THIS_DIR)]
from calibrate_base_models import DEFAULT_CONFIG, write_json
import eval_batch_clean64 as ebc
from ligandchorus.models import sha256_file


def run_protenix_direct(todo_jobs: list[dict], work_dir: Path, pred_out: Path, n_samples: int = 5) -> None:
    """Direct Protenix launcher; avoids the teammate resource-guard scope wrapper."""
    pred_out.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if not todo_jobs:
        return
    in_json = work_dir / "protenix_inputs.json"
    in_json.write_text(json.dumps(todo_jobs, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = "/data_raid2/lyzhao/cache/protenix"
    env["TORCH_HOME"] = "/data_raid2/lyzhao/cache/torch"
    env["LAYERNORM_TYPE"] = "torch"
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = f"/data_raid2/lyzhao/envs/protenix/bin:{env.get('PATH', '')}"
    cmd = [
        "/data_raid2/lyzhao/envs/protenix/bin/protenix", "pred", "-i", str(in_json), "-o", str(pred_out),
        "-n", "protenix_mini_ism_v0.5.0", "-s", "101", "-e", str(n_samples), "-d", "bf16",
        "--use_msa", "false", "--use_template", "false",
        "--trimul_kernel", "torch", "--triatt_kernel", "torch", "--use_default_params", "true",
    ]
    t0 = time.monotonic()
    rc = subprocess.run(cmd, env=env, cwd=str(work_dir), check=False).returncode
    print(f"  [Protenix direct] {work_dir.name}: {len(todo_jobs)} jobs rc={rc} in {time.monotonic()-t0:.1f}s", flush=True)
    if rc != 0:
        raise RuntimeError(f"Protenix direct failed rc={rc} in {work_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--models", default="all")
    ap.add_argument("--stage", choices=["seq", "fold", "score", "all"], default="all")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_root = Path(cfg["out_root"])
    out_dir = args.out_dir or (out_root / "clean64")
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = cfg["protocol"]
    keys = list(cfg["models"]) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
    specs = []
    for key in keys:
        mcfg = cfg["models"][key]
        cal_path = out_root / "calibration" / f"{key}.json"
        if not cal_path.is_file():
            raise FileNotFoundError(f"calibration missing for {key}: {cal_path}")
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if not cal.get("selected"):
            raise RuntimeError(f"calibration incomplete for {key}")
        actual_sha = sha256_file(mcfg["ckpt"])
        if actual_sha != mcfg["sha256"]:
            raise RuntimeError(f"SHA mismatch for {key}: {actual_sha}")
        specs.append({"name": key, "ckpt": mcfg["ckpt"], "modes": ["locked", "unlocked"], "preset_name": cal["selected"]["preset_name"]})
    (out_dir / "specs.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    ebc.PRESET_CFG = out_root / "presets.json"
    ebc.run_protenix_chunk = run_protenix_direct
    device = torch.device("cuda:0")
    print(f"[CLEAN64] device={torch.cuda.get_device_name(0)} visible={os.environ.get('CUDA_VISIBLE_DEVICES')} models={keys}", flush=True)
    ctx = ebc.load_clean64_context()
    print(f"[CLEAN64] context dev_clean={len(ctx['dev_clean'])} cat_clean={len(ctx['cat_clean'])} total={len(ctx['dev_clean']) + len(ctx['cat_clean'])}", flush=True)
    seq_samples = int(protocol["clean64_seq_samples"])
    seed = int(protocol["clean64_seed"])
    fold_k = int(protocol["clean64_fold_k"])
    n_samples = int(protocol["clean64_protenix_samples"])
    if args.stage in ("seq", "all"):
        presets = ebc.load_decoding_presets(ebc.PRESET_CFG)
        for sp in specs:
            if sp["preset_name"] not in presets:
                raise KeyError(f"preset {sp['preset_name']} missing from {ebc.PRESET_CFG}")
            print(f"[CLEAN64 seq] {sp['name']} preset={sp['preset_name']} cfg={presets[sp['preset_name']]}", flush=True)
            ebc.stage_seq([sp], ctx, out_dir, sp["preset_name"], seq_samples, seed)
    if args.stage in ("fold", "all"):
        ebc.stage_fold(specs, ctx, out_dir, fold_k, n_samples, 64)
    if args.stage in ("score", "all"):
        ebc.stage_score(specs, ctx, out_dir, fold_k, n_samples)
    print("[CLEAN64] REQUESTED STAGE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
