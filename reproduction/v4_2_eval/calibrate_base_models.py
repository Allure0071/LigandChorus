#!/usr/bin/env python3
"""Diversity calibration of base checkpoints on the frozen V4.1-val.1 split.

Primary decoding mode is the historical 3+1 BF16 sampler. For each checkpoint
we adaptively search (inside, outside) temperatures toward the historical
targets pocket=15.10%, chain=20.00% using the same acceptance window and
selection score as eval_v4data_m5_full.py. Encodings are computed once per
model and reused across candidate temperatures.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
V42_DIR = THIS_DIR.parent / "v4_2"
sys.path[:0] = [str(THIS_DIR), str(V42_DIR), str(REPO_ROOT)]

from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint, sha256_file, verify_encoder_frozen
from v41_validation import DEFAULT_DETAIL_METADATA, DEFAULT_VAL_SOURCE_ROOT, load_v41_rows

DEFAULT_CONFIG = REPO_ROOT / "configs" / "base_eval_models.json"
ENCODER = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sample_with_cfg(model, enc, mask, design, *, samples: int, seed: int, cfg: dict):
    return model.sample_v2(
        enc, mask, design, samples=samples,
        inside=float(cfg["inside"]), outside=float(cfg["outside"]),
        rounds=int(cfg["rounds"]), refine_rounds=int(cfg["refine_rounds"]),
        remask_frac=float(cfg.get("remask_frac", 0.20)),
        shell_bonus=float(cfg.get("shell_bonus", 0.0)),
        seed=seed, use_bf16=True,
    )


def build_validation_cache(model, rows: list[dict], device: torch.device, cfg: dict) -> list[dict]:
    out = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, row in enumerate(rows):
            rec = load_record(DEFAULT_VAL_SOURCE_ROOT / row["npz_relpath"])
            feat = structure_to_feature_dict(rec, device, include_ctx48=True)
            enc = model.encode(feat)
            native = feat["S"]
            score_mask = (
                feat["mask"].bool()
                & torch.isin(feat["chain_labels"], torch.tensor(row["target_chain_labels"], device=device, dtype=torch.long))
                & (native >= 0) & (native < 20)
            )
            ch_idx = torch.nonzero(score_mask[0], as_tuple=False).flatten().cpu().numpy()
            nat_sub = native[0, ch_idx].cpu().numpy()
            g2l = {int(g): li for li, g in enumerate(ch_idx.tolist())}
            pkt_local = [g2l[int(p)] for p in row["pocket_positions_global"] if int(p) in g2l]
            out.append({
                "subset": row["val_subset"],
                "enc": tuple(t.detach() if torch.is_tensor(t) else t for t in enc),
                "mask": feat["mask"], "design": feat["mask"].bool() & feat["chain_mask"].bool(),
                "ch_idx": ch_idx, "nat_sub": nat_sub, "pkt_local": pkt_local,
            })
            if (i + 1) % 50 == 0 or i + 1 == len(rows):
                print(f"  cached validation encodings {i+1}/{len(rows)} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out


def evaluate_candidate(model, val_pre: list[dict], rows: list[dict], cfg: dict, samples: int, seed_base: int) -> dict:
    pr, cr, pd, cd, nov_pr, fam_pr = [], [], [], [], [], []
    per_row = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for i, item in enumerate(val_pre):
            tok = sample_with_cfg(
                model, item["enc"], item["mask"], item["design"],
                samples=samples, seed=seed_base + i, cfg=cfg,
            )
            sub = tok[:, item["ch_idx"]].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(sub, item["nat_sub"], item["pkt_local"])
            pr.append(m["pocket_recovery"]); cr.append(m["chain_recovery"])
            pd.append(m["pocket_diversity"]); cd.append(m["chain_diversity"])
            if item["subset"] == "val_v3_novel_fam":
                nov_pr.append(m["pocket_recovery"])
            if item["subset"] == "val_v3_in_family":
                fam_pr.append(m["pocket_recovery"])
            per_row.append({
                "key": rows[i]["key"], "subset": rows[i]["val_subset"],
                "pocket_recovery": m["pocket_recovery"], "chain_recovery": m["chain_recovery"],
                "pocket_diversity": m["pocket_diversity"], "chain_diversity": m["chain_diversity"],
            })
    return {
        "inside": float(cfg["inside"]), "outside": float(cfg["outside"]),
        "pkt_rec": round(statistics.mean(pr) * 100, 2),
        "nov_pkt_rec": round(statistics.mean(nov_pr) * 100, 2),
        "in_family_pkt_rec": round(statistics.mean(fam_pr) * 100, 2),
        "chn_rec": round(statistics.mean(cr) * 100, 2),
        "pkt_div": round(statistics.mean(pd) * 100, 2),
        "chn_div": round(statistics.mean(cd) * 100, 2),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "_per_row": per_row,
    }


def calibrate_model(key: str, model_cfg: dict, cfg: dict, out_root: Path, device: torch.device) -> dict:
    targets = cfg["targets"]
    cal_cfg = cfg["calibration"]
    protocol = cfg["protocol"]
    model_dir = out_root / "calibration"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / f"{key}.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    if existing is not None and existing.get("selected") is not None:
        print(f"[CAL] Reusing completed calibration for {key}", flush=True)
        return existing

    ckpt = Path(model_cfg["ckpt"])
    actual_sha = sha256_file(ckpt)
    if actual_sha != model_cfg["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {key}: {actual_sha} != {model_cfg['sha256']}")
    print(f"[CAL] {key} {model_cfg['display_name']} sha={actual_sha[:12]}", flush=True)
    model, kind = load_checkpoint(ckpt, device)
    if not verify_encoder_frozen(model, ENCODER):
        raise RuntimeError(f"Gate-0 failed: encoder changed for {key}")
    print(f"[CAL] Gate-0 OK kind={kind} encoder frozen", flush=True)

    rows = load_v41_rows(Path(protocol["validation"]), DEFAULT_DETAIL_METADATA)
    if len(rows) != 343:
        raise ValueError(f"expected 343 validation rows, got {len(rows)}")
    val_pre = build_validation_cache(model, rows, device, cfg)
    print(f"[CAL] {key} validation cache ready: {len(val_pre)} cases", flush=True)

    state = {
        "model_key": key, "display_name": model_cfg["display_name"], "ckpt": str(ckpt), "ckpt_sha256": actual_sha,
        "validation": "V4.1-val.1", "n_val": len(rows), "mode": "3+1 BF16",
        "targets": targets,
        "evaluations": existing.get("evaluations", []) if existing else [],
        "selected": None,
    }
    done = {(round(e["inside"], 3), round(e["outside"], 3)): e for e in state["evaluations"]}

    def get_eval(t_in: float, t_out: float) -> dict:
        t_in, t_out = round(float(t_in), 3), round(float(t_out), 3)
        k = (round(t_in, 3), round(t_out, 3))
        if k in done:
            return done[k]
        c = {
            "inside": t_in, "outside": t_out, "rounds": int(cal_cfg["rounds"]),
            "refine_rounds": int(cal_cfg["refine_rounds"]), "remask_frac": float(cal_cfg["remask_frac"]),
            "shell_bonus": float(cal_cfg["shell_bonus"]),
        }
        res = evaluate_candidate(model, val_pre, rows, c, int(cal_cfg["samples"]), int(protocol["seed_validation"]))
        per_row = res.pop("_per_row")
        row_path = model_dir / f"{key}__per_row__{t_in:.3f}_{t_out:.3f}.json"
        write_json(row_path, {"model": key, "cfg": c, "per_sample": per_row})
        state["evaluations"].append(res)
        done[k] = res
        write_json(out_path, state)
        print(
            f"    [CAL {key}] T_in={t_in:.3f} T_out={t_out:.3f} | pkt={res['pkt_rec']:.2f}% chn={res['chn_rec']:.2f}% "
            f"nov={res['nov_pkt_rec']:.2f}% in={res['in_family_pkt_rec']:.2f}% | div={res['pkt_div']:.2f}/{res['chn_div']:.2f}% "
            f"({res['elapsed_s']}s)",
            flush=True,
        )
        return res

    t_in, t_out = float(cal_cfg["start_inside"]), float(cal_cfg["start_outside"])
    max_evals = int(cal_cfg["max_evals"])
    while len(state["evaluations"]) < max_evals:
        res = get_eval(t_in, t_out)
        dp = res["pkt_div"] - float(targets["pocket_diversity_pct"])
        dc = res["chn_div"] - float(targets["chain_diversity_pct"])
        in_window = (float(targets["pocket_diff_low_pp"]) <= dp <= float(targets["pocket_diff_high_pp"])
                     and float(targets["chain_diff_low_pp"]) <= dc <= float(targets["chain_diff_high_pp"]))
        if in_window:
            break
        next_in, next_out = t_in, t_out
        if dp > float(targets["pocket_diff_high_pp"]):
            next_in = max(float(cal_cfg["min_inside"]), t_in - float(cal_cfg["step_inside"]))
        elif dp < float(targets["pocket_diff_low_pp"]):
            next_in = min(float(cal_cfg["max_inside"]), t_in + float(cal_cfg["step_inside"]))
        if dc > float(targets["chain_diff_high_pp"]):
            next_out = max(float(cal_cfg["min_outside"]), t_out - float(cal_cfg["step_outside"]))
        elif dc < float(targets["chain_diff_low_pp"]):
            next_out = min(float(cal_cfg["max_outside"]), t_out + float(cal_cfg["step_outside"]))
        if (round(next_in, 3), round(next_out, 3)) in done:
            break
        t_in, t_out = next_in, next_out

    def score(e: dict) -> float:
        return 1.2 * abs(e["pkt_div"] - float(targets["pocket_diversity_pct"])) + abs(e["chn_div"] - float(targets["chain_diversity_pct"]))

    feasible = [e for e in state["evaluations"]
                if float(targets["pocket_diff_low_pp"]) <= e["pkt_div"] - float(targets["pocket_diversity_pct"]) <= float(targets["pocket_diff_high_pp"])
                and e["chn_div"] - float(targets["chain_diversity_pct"]) >= float(targets["chain_diff_low_pp"])]
    chosen = min(feasible, key=score) if feasible else min(state["evaluations"], key=score)
    selected_cfg = {
        "inside": chosen["inside"], "outside": chosen["outside"], "rounds": int(cal_cfg["rounds"]),
        "refine_rounds": int(cal_cfg["refine_rounds"]), "remask_frac": float(cal_cfg["remask_frac"]),
        "shell_bonus": float(cal_cfg["shell_bonus"]), "use_bf16": True,
        "description": f"{model_cfg['display_name']} · 3+1 BF16 · diversity-calibrated on V4.1-val.1 (pkt {chosen['pkt_div']:.2f}% / chain {chosen['chn_div']:.2f}%)",
    }
    state["selected"] = {
        "preset_name": f"{key}_3p1_v41val", "cfg": selected_cfg, "metrics": chosen,
        "feasible": bool(feasible), "n_evals": len(state["evaluations"]), "selection_score": round(score(chosen), 4),
    }
    write_json(out_path, state)
    print(f"  >>> SELECTED {key}: T_in={chosen['inside']:.3f} T_out={chosen['outside']:.3f} feasible={bool(feasible)} "
          f"pkt_div={chosen['pkt_div']:.2f}% chn_div={chosen['chn_div']:.2f}%", flush=True)
    del model, val_pre
    torch.cuda.empty_cache()
    return state


def refresh_presets(out_root: Path, cfg: dict) -> None:
    presets = {}
    for key in cfg["models"]:
        p = out_root / "calibration" / f"{key}.json"
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("selected"):
                presets[data["selected"]["preset_name"]] = data["selected"]["cfg"]
    write_json(out_root / "presets.json", presets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--models", default="all", help="comma-separated model keys or all")
    ap.add_argument("--out-root", type=Path, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_root = (args.out_root or Path(cfg["out_root"])).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(cfg["gpu_physical_id"]):
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must equal {cfg['gpu_physical_id']}, got {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    device = torch.device("cuda:0")
    print(f"[CAL] device={torch.cuda.get_device_name(0)} visible={os.environ.get('CUDA_VISIBLE_DEVICES')} out={out_root}", flush=True)
    keys = list(cfg["models"]) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
    for key in keys:
        if key not in cfg["models"]:
            raise KeyError(key)
        calibrate_model(key, cfg["models"][key], cfg, out_root, device)
        refresh_presets(out_root, cfg)
    print("[CAL] ALL REQUESTED MODELS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
