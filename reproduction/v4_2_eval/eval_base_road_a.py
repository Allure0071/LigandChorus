#!/usr/bin/env python3
"""RoadA-WT74 True-Holo three-dimensional evaluation for calibrated base models.

Uses the new V4.1 General-93 panel/native references for WT74 (74 enzymes), K=2
generated sequences per enzyme from the same model-specific calibrated 3+1
preset used for sequence panels, Protenix-Mini-ISM v0.5.0 (-e 5, seed 101,
zero MSA, default params) and picks the Protenix best-ranked trajectory per
candidate. Blind-65 is never referenced.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
TEAM_SCRIPTS = Path("/data_raid2/yxhuang/LigandChorus_v3/scripts")
sys.path[:0] = [str(THIS_DIR), str(THIS_DIR.parent / "v4_2"), str(REPO_ROOT), str(TEAM_SCRIPTS)]
from calibrate_base_models import DEFAULT_CONFIG, write_json
from ligandchorus.data import load_record
from ligandchorus.models import sha256_file
from eval_enzbench_dev_3d import eval_protenix_best_sample

PTX_BIN = Path("/data_raid2/lyzhao/envs/protenix/bin/protenix")
PTX_ROOT = Path("/data_raid2/lyzhao/cache/protenix")
TORCH_CACHE = Path("/data_raid2/lyzhao/cache/torch")
OLD_WT_INPUTS = Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_inputs.json")
RARE_WT_INPUTS = Path("/data_raid2/lyzhao/road_a_rare12_wt_audit_20261218/protenix_inputs.json")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def display_pct(v: float) -> float:
    return round(float(v) * 100.0, 2)


def run_protenix(todo: list[dict], work_dir: Path, pred_out: Path, n_samples: int) -> None:
    pred_out.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if not todo:
        return
    in_json = work_dir / "protenix_inputs.json"
    in_json.write_text(json.dumps(todo, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = str(PTX_ROOT)
    env["TORCH_HOME"] = str(TORCH_CACHE)
    env["LAYERNORM_TYPE"] = "torch"
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = f"{PTX_BIN.parent}:{env.get('PATH', '')}"
    cmd = [
        str(PTX_BIN), "pred", "-i", str(in_json), "-o", str(pred_out), "-n", "protenix_mini_ism_v0.5.0",
        "-s", "101", "-e", str(n_samples), "-d", "bf16", "--use_msa", "false", "--use_template", "false",
        "--trimul_kernel", "torch", "--triatt_kernel", "torch", "--use_default_params", "true",
    ]
    print(f"  [Protenix] {work_dir.name}: {len(todo)} complexes, -e {n_samples}", flush=True)
    rc = subprocess.run(cmd, env=env, cwd=str(work_dir), check=False).returncode
    print(f"  [Protenix] rc={rc}", flush=True)
    if rc != 0:
        raise RuntimeError(f"Protenix failed rc={rc} in {work_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--models", default="all")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    protocol = cfg["protocol"]
    out_root = Path(cfg["out_root"])
    root = out_root / "road_a_wt74"
    root.mkdir(parents=True, exist_ok=True)
    keys = list(cfg["models"]) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]

    wt74_rows = []
    for line in Path(protocol["road_a_keys"]).read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            pdb_id, source, sc_tm, gate = line.split("\t")
            wt74_rows.append({"key": pdb_id, "source": source, "wt_scTM": float(sc_tm)})
    wt74_keys = [r["key"] for r in wt74_rows]
    if len(wt74_keys) != 74:
        raise ValueError(f"expected 74 WT keys, got {len(wt74_keys)}")
    rows = {r["key"]: r for r in load_jsonl(Path(protocol["general93_panel"]))}
    refs = {r["key"]: r for r in load_jsonl(Path(protocol["general93_refs"]))}
    old_inputs = {j["name"]: j for j in json.loads(OLD_WT_INPUTS.read_text(encoding="utf-8"))}
    rare_inputs = {j["name"]: j for j in json.loads(RARE_WT_INPUTS.read_text(encoding="utf-8"))}
    base_inputs = {}
    for k in wt74_keys:
        if k in old_inputs:
            base_inputs[k] = old_inputs[k]
        elif k in rare_inputs:
            base_inputs[k] = rare_inputs[k]
        else:
            raise KeyError(f"no verified WT input for {k}")
    write_json(root / "wt74_inputs_source_map.json", {k: ("historical_dev81" if k in old_inputs else "rare12_20261218") for k in wt74_keys})

    native = {}
    for k in wt74_keys:
        r = rows[k]
        rec = load_record(Path(r["e18_input_path"]))
        cl = int(r.get("target_chain_label", 0))
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        nat_y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            nat_y = nat_y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        ref = refs[k]
        if len(nat_ca) != len(ref["native_sequence"]):
            raise ValueError(f"{k}: target chain CA {len(nat_ca)} != ref sequence {len(ref['native_sequence'])}")
        native[k] = (nat_ca, [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_ca)], nat_y, r["modality"])
    print(f"[RoadA-WT74] prepared {len(base_inputs)} verified inputs, native arrays ready", flush=True)
    if args.prepare_only:
        return

    fold_k = int(protocol["road_a_fold_k"])
    n_samples = int(protocol["road_a_protenix_samples"])
    for key in keys:
        mcfg = cfg["models"][key]
        external = bool(mcfg.get("external"))
        if external:
            preset = {"name": "external_native_unlocked", "setting": mcfg.get("native_setting", "native settings")}
            cal_metrics = None
            model_sha = "external:" + mcfg.get("native_setting", "native")
            seq_path = out_root / "external_baselines" / key / "general93" / "sequences" / f"{key}.json"
        else:
            cal = json.loads((out_root / "calibration" / f"{key}.json").read_text(encoding="utf-8"))
            preset = cal["selected"]["cfg"]
            cal_metrics = cal["selected"]["metrics"]
            model_sha = mcfg["sha256"]
            seq_path = out_root / "sequences_general93" / f"{key}.json"
        if not seq_path.is_file():
            raise FileNotFoundError(f"run eval_base_sequences.py first: {seq_path}")
        sdata = json.loads(seq_path.read_text(encoding="utf-8"))
        seq_by_key = {e["key"]: e["sequences"] for e in sdata["entries"]}
        model_dir = root / key
        pred_out = model_dir / "preds"
        work_dir = model_dir / "protenix_work"
        pred_out.mkdir(parents=True, exist_ok=True)
        result_path = model_dir / "road_a_wt74_summary.json"
        if result_path.is_file():
            old = json.loads(result_path.read_text(encoding="utf-8"))
            if old.get("n") == 74 and old.get("ckpt_sha256") == model_sha:
                print(f"[RoadA] Reusing completed {key}", flush=True)
                continue
        todo = []
        for k in wt74_keys:
            seqs = seq_by_key[k][:fold_k]
            if len(seqs) != fold_k:
                raise ValueError(f"{key}/{k}: only {len(seqs)} sequences")
            for si, seq in enumerate(seqs):
                jn = f"{k}__s{si}"
                if not list((pred_out / jn).rglob(f"*_sample_{n_samples - 1}.cif")):
                    e = json.loads(json.dumps(base_inputs[k]))
                    e["name"] = jn
                    e["sequences"][0]["proteinChain"]["sequence"] = seq
                    todo.append(e)
        print(f"[RoadA] {key} {mcfg['display_name']} preset={preset.get('inside', preset.get('setting'))}/{preset.get('outside','native')} todo={len(todo)}/{len(wt74_keys)*fold_k}", flush=True)
        run_protenix(todo, work_dir, pred_out, n_samples)
        per_enzyme = []
        for k in wt74_keys:
            nat_ca, pkt_idx, nat_y, modality = native[k]
            sm = []
            for si in range(fold_k):
                rec = eval_protenix_best_sample(pred_out, f"{k}__s{si}", nat_ca, pkt_idx, nat_y, n_samples)
                if rec is not None:
                    rec["sample_idx"] = si
                    sm.append(rec)
            if len(sm) != fold_k:
                raise RuntimeError(f"{key}/{k}: only {len(sm)}/{fold_k} scored")
            agg = {}
            for mk in ("scTM", "scRMSD", "pkt_global", "pkt_local", "ipTM", "pTM", "pLDDT", "ranking_score"):
                vals = [float(x[mk]) for x in sm if x.get(mk) is not None]
                agg[mk] = round(statistics.mean(vals), 4) if vals else None
            ligvals = [float(x["ligC"]) for x in sm if x.get("ligC") is not None]
            agg["ligC"] = round(statistics.mean(ligvals), 3) if ligvals else None
            for mk in ("pass_tm08", "pass_pktg2", "pass_lig3", "pass_phys_strict", "pass_holo_iptm07"):
                agg[mk] = round(100.0 * statistics.mean(float(bool(x.get(mk))) for x in sm), 2)
            per_enzyme.append({"key": k, "modality": modality, "source_subset": rows[k].get("test_subset"), **agg, "candidates": sm})
        summary = {
            "model_key": key, "display_name": mcfg["display_name"], "ckpt": mcfg.get("ckpt", "external"), "ckpt_sha256": model_sha, "external": external,
            "panel": "RoadA-WT74", "n": len(per_enzyme), "subset_composition": {"Dev-81": 62, "Rare-12": 12},
            "preset": preset, "calibration_metrics": cal_metrics,
            "protocol": {"fold_k": fold_k, "protenix_samples": n_samples, "seed": 101, "model": "protenix_mini_ism_v0.5.0", "use_default_params": True, "msa": False, "template": False},
        }
        for mk in ("scTM", "scRMSD", "pkt_global", "pkt_local", "ligC", "ipTM", "pTM", "pLDDT", "ranking_score"):
            vals = [float(e[mk]) for e in per_enzyme if e.get(mk) is not None]
            summary[f"mean_{mk}"] = round(statistics.mean(vals), 4) if vals else None
        for mk in ("pass_tm08", "pass_pktg2", "pass_lig3", "pass_phys_strict", "pass_holo_iptm07"):
            summary[f"{mk}_pct"] = round(statistics.mean(float(e[mk]) for e in per_enzyme), 2)
        summary["per_enzyme"] = per_enzyme
        write_json(result_path, summary)
        print(f"[RoadA DONE] {key}: n={len(per_enzyme)} scTM={summary['mean_scTM']:.4f} scRMSD={summary['mean_scRMSD']:.3f} "
              f"pktG={summary['mean_pkt_global']:.3f} pktL={summary['mean_pkt_local']:.3f} ligC={summary['mean_ligC']} "
              f"physStrict={summary['pass_phys_strict_pct']:.2f}%", flush=True)
    print("[RoadA] ALL REQUESTED MODELS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
