#!/usr/bin/env python3
"""Controlled 2x(AR + Stage1/Stage2/M5 x {3+1, 8+2}) Road B-1 Attribution Experiment.

Directly answers three causal questions on the exact same EnzBench-Dev anchored enzyme panel
(35 enzymes for sequence K=10; 30 WT-foldable enzymes for True-Holo Protenix-Mini-ISM -e 5 K=4)
under strictly identical seeds, identical decoding hyperparameters, and unfixed-only scoring:

  1. Architecture Interaction (DiD):
       DiD_arch = [V3(locked) - V3(unlocked)] - [AR(locked) - AR(unlocked)]
     Does locking catalytic anchors help parallel masked diffusion significantly more than AR?
  2. Stage-2 Adapter Attribution (matched decoding preset):
       Delta_adapter = V3_Stage2 - V3_Stage1  (for both 3+1 and 8+2, locked and unlocked)
  3. Stage-3 M5 Post-Training Attribution (matched decoding preset):
       Delta_m5 = V3_M5 - V3_Stage2           (for both 3+1 and 8+2, locked and unlocked)

Strictly NEVER touches sealed EnzBench-Blind.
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ligandchorus.evaluation import paired_bootstrap_ci
from ligandchorus.infer import infer_record
from ligandchorus.models import DecodingPreset, load_checkpoint, load_decoding_presets
from ligandchorus.rl_rewards import tokens_to_sequence

from eval_enzbench_dev_3d import sample_official_ar, thermal_guard
from eval_road_a_v31_audit import parse_native_hetatm_entities
from road_b1_quality import entity_count, summary_with_quality
from ligand_inventory import check_cached_context, save_context
from eval_road_b1_inpainting import (
    build_road_b1_cache,
    eval_b1_protenix_best_sample,
    load_official_ar_no_sidechain,
    parse_cif_backbone_and_heavy,
    sample_ar_inpaint,
    sample_v3_inpaint,
    score_inpainting_tokens,
    summarize_b1_protenix,
    summarize_b1_seq_entries,
)

ALL_MODELS = [
    "official_ar",
    "stage1_3p1",
    "stage2_3p1",
    "m5_3p1",
    "stage1_8p2",
    "stage2_8p2",
    "m5_8p2",
]
ALL_MODES = ["unlocked", "locked"]


def build_attribution_specs(args) -> list[dict]:
    preset_cfg = args.preset_config
    if preset_cfg is None:
        default_cfg = REPO_ROOT / "configs" / "decoding_presets.json"
        if default_cfg.is_file():
            preset_cfg = default_cfg
    presets = load_decoding_presets(preset_cfg)
    p_3p1: DecodingPreset = presets["v3_m5_strict_3p1"]
    p_8p2: DecodingPreset = presets["v3_m5_warm_8p2"]

    specs = [
        {
            "name": "official_ar",
            "label": "Official LigandMPNN (AR 0.10, no-SC)",
            "kind": "official_ar",
            "weights": args.ar_weights,
            "temperature": 0.10,
            "schedule": "ar",
        },
        {
            "name": "stage1_3p1",
            "label": f"V3 Stage 1 (3+1, {p_3p1.inside:.2f}/{p_3p1.outside:.2f}, sb={p_3p1.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.stage1_weights,
            "preset": p_3p1,
            "schedule": "3p1",
        },
        {
            "name": "stage2_3p1",
            "label": f"V3 Stage 2 (3+1, {p_3p1.inside:.2f}/{p_3p1.outside:.2f}, sb={p_3p1.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.stage2_weights,
            "preset": p_3p1,
            "schedule": "3p1",
        },
        {
            "name": "m5_3p1",
            "label": f"V3-M5 (3+1, {p_3p1.inside:.2f}/{p_3p1.outside:.2f}, sb={p_3p1.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": p_3p1,
            "schedule": "3p1",
        },
        {
            "name": "stage1_8p2",
            "label": f"V3 Stage 1 (8+2, {p_8p2.inside:.2f}/{p_8p2.outside:.2f}, sb={p_8p2.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.stage1_weights,
            "preset": p_8p2,
            "schedule": "8p2",
        },
        {
            "name": "stage2_8p2",
            "label": f"V3 Stage 2 (8+2, {p_8p2.inside:.2f}/{p_8p2.outside:.2f}, sb={p_8p2.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.stage2_weights,
            "preset": p_8p2,
            "schedule": "8p2",
        },
        {
            "name": "m5_8p2",
            "label": f"V3-M5 (8+2, {p_8p2.inside:.2f}/{p_8p2.outside:.2f}, sb={p_8p2.shell_bonus:+.2f})",
            "kind": "v3",
            "weights": args.m5_weights,
            "preset": p_8p2,
            "schedule": "8p2",
        },
    ]
    allow = set(args.models.split(",")) if args.models else set(ALL_MODELS)
    return [s for s in specs if s["name"] in allow]


def run_stage_seq(args, specs: list[dict], modes: list[str], cache: list[dict], out_dir: Path) -> None:
    seq_dir = out_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ar_model = None
    loaded_v3: dict[Path, tuple] = {}

    for sp in specs:
        mname = sp["name"]
        for mode in modes:
            cond = f"{mname}__{mode}"
            out_p = seq_dir / f"{cond}.json"
            if out_p.is_file() and not args.overwrite:
                print(f"[Attr | seq] Reusing cached {out_p.name}", flush=True)
                continue
            if sp["weights"] is None:
                raise ValueError(f"Missing weights for {mname}")

            if sp["kind"] == "official_ar" and ar_model is None:
                ar_model = load_official_ar_no_sidechain(sp["weights"], device)
            elif sp["kind"] == "v3" and sp["weights"] not in loaded_v3:
                loaded_v3[sp["weights"]] = load_checkpoint(sp["weights"], device)

            t0 = time.monotonic()
            locked = mode == "locked"
            print(f"[Attr | seq] Running {cond} on {len(cache)} enzymes (K={args.seq_samples}) ...", flush=True)

            per_entry = []
            for item in cache:
                seed = args.seed + item["idx"]
                if sp["kind"] == "official_ar":
                    if locked:
                        tok_full = sample_ar_inpaint(
                            ar_model,
                            item["rec"],
                            device,
                            full_fixed_positions=item["full_fixed"],
                            fixed_token_map=item["fixed_tok_map"],
                            samples=args.seq_samples,
                            temperature=sp["temperature"],
                            seed=seed,
                        )
                    else:
                        tok_full = sample_official_ar(
                            ar_model,
                            item["rec"],
                            device,
                            samples=args.seq_samples,
                            temperature=sp["temperature"],
                            seed=seed,
                        )
                else:
                    model, kind = loaded_v3[sp["weights"]]
                    if locked:
                        tok_full = sample_v3_inpaint(
                            model,
                            kind,
                            item["rec"],
                            device,
                            sp["preset"],
                            full_fixed_positions=item["full_fixed"],
                            fixed_token_map=item["fixed_tok_map"],
                            samples=args.seq_samples,
                            seed=seed,
                        )
                    else:
                        tok_full = infer_record(
                            model,
                            kind,
                            item["rec"],
                            device,
                            sp["preset"],
                            samples=args.seq_samples,
                            seed=seed,
                        )

                tok_sub = tok_full.detach().cpu().numpy()[:, item["ch_idx"]]
                anchor = item["anchor"]
                metrics = score_inpainting_tokens(tok_sub, item["native_tok"], anchor, require_locked=locked)
                seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
                per_entry.append(
                    {
                        "key": anchor["key"],
                        "modality": anchor["modality"],
                        "ec1": anchor["ec1"],
                        "family_id": anchor["family_id"],
                        "is_post_lmpnn": anchor["is_post_lmpnn"],
                        "length": anchor["length"],
                        "anchor_type": anchor["anchor_type"],
                        "fixed_positions_0based": anchor["fixed_positions_0based"],
                        **metrics,
                        "sequences": seqs,
                    }
                )

            summary = summarize_b1_seq_entries(per_entry, f"{sp['label']} [{mode}]", round(time.monotonic() - t0, 1))
            out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
            a = summary["all_anchors"]
            print(
                f"  -> [{cond}] lock={a['anchor_lock_rate']*100:.1f}% | "
                f"2nd={a['second_shell_recovery_mean']*100:.2f}% (pol={a['second_shell_polar_retention_mean']*100:.2f}%) | "
                f"uPkt={a['unfixed_pocket_recovery_mean']*100:.2f}% (div={a['unfixed_pocket_diversity_mean']*100:.2f}%) | "
                f"uChn={a['unfixed_chain_recovery_mean']*100:.2f}% ({summary['elapsed_s']}s)",
                flush=True,
            )

    loaded_v3.clear()
    ar_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_stage_protenix(args, specs: list[dict], modes: list[str], cache: list[dict], out_dir: Path) -> None:
    ptx_dir = out_dir / "protenix_k4"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "sequences"

    wt_sum = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_set = {
        x["key"] for x in wt_sum["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80
    }
    base_inputs = {j["name"]: j for j in json.loads(args.ism_wt_inputs.read_text(encoding="utf-8"))}
    b1_foldable = [item for item in cache if item["anchor"]["key"] in foldable_set and item["anchor"]["key"] in base_inputs]

    nat_ents_map = {
        item["anchor"]["key"]: parse_native_hetatm_entities(Path(item["row"]["backbone_pdb_path"]))
        for item in b1_foldable
    }
    wt_heavy_map: dict[str, list[dict[str, np.ndarray]]] = {}
    if args.wt_cif_dir and args.wt_cif_dir.is_dir():
        for item in b1_foldable:
            k = item["anchor"]["key"]
            cifs = sorted((args.wt_cif_dir / k).rglob("*_sample_0.cif"))
            if cifs:
                _, wh, _, _ = parse_cif_backbone_and_heavy(cifs[0])
                wt_heavy_map[k] = wh

    env = os.environ.copy()
    env["PROTENIX_ROOT_DIR"] = str(args.protenix_root)
    env["TORCH_HOME"] = str(args.torch_cache)
    env["LAYERNORM_TYPE"] = "torch"
    env["PATH"] = f"{args.protenix_bin.parent}:{env.get('PATH', '')}"

    conds = []
    if args.conditions:
        conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    else:
        for sp in specs:
            for mode in modes:
                conds.append(f"{sp['name']}__{mode}")

    print(
        f"[Attr | protenix] {len(b1_foldable)} WT-foldable anchored enzymes x K={args.fold_k} "
        f"(-e {args.protenix_samples}) for {len(conds)} conditions",
        flush=True,
    )

    for cond in conds:
        res_json = ptx_dir / f"{cond}.json"
        check_cached_context(ptx_dir / cond, base_inputs)
        if res_json.is_file() and not args.overwrite:
            print(f"[Attr | protenix] Reusing cached {res_json.name}", flush=True)
            continue
        seq_json = seq_dir / f"{cond}.json"
        if not seq_json.is_file():
            print(f"[Attr | protenix] Missing {seq_json.name}, skipping.", flush=True)
            continue

        thermal_guard()
        t0 = time.monotonic()
        sdata = json.loads(seq_json.read_text(encoding="utf-8"))
        seq_by_key = {e["key"]: e["sequences"][: args.fold_k] for e in sdata["entries"]}

        model_work = ptx_dir / cond
        pred_out = model_work / "preds"
        pred_out.mkdir(parents=True, exist_ok=True)

        all_jobs = []
        todo_jobs = []
        for item in b1_foldable:
            k = item["anchor"]["key"]
            for si, seq in enumerate(seq_by_key[k]):
                jname = f"{k}__s{si}"
                entry = json.loads(json.dumps(base_inputs[k]))
                entry["name"] = jname
                entry["sequences"][0]["proteinChain"]["sequence"] = seq
                all_jobs.append((item, si, jname))
                done_cifs = list((pred_out / jname).rglob(f"*_sample_{args.protenix_samples - 1}.cif"))
                if args.overwrite or not done_cifs:
                    todo_jobs.append(entry)

        save_context(model_work, base_inputs, all_jobs)
        if todo_jobs:
            in_json = model_work / "protenix_inputs.json"
            in_json.write_text(json.dumps(todo_jobs, indent=2), encoding="utf-8")
            cmd = [
                str(args.protenix_bin),
                "pred",
                "-i", str(in_json),
                "-o", str(pred_out),
                "-n", "protenix_mini_ism_v0.5.0",
                "-s", "101",
                "-e", str(args.protenix_samples),
                "-d", "bf16",
                "--use_msa", "false",
                "--use_template", "false",
                "--trimul_kernel", "torch",
                "--triatt_kernel", "torch",
                "--use_default_params", "true",
            ]
            print(f"  [protenix:{cond}] Running {len(todo_jobs)}/{len(all_jobs)} True-Holo complexes ...", flush=True)
            proc = subprocess.run(cmd, env=env, cwd=str(model_work), check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Protenix CLI failed for {cond} with rc={proc.returncode}")

        by_key = defaultdict(list)
        for item, si, jname in all_jobs:
            k = item["anchor"]["key"]
            rec = eval_b1_protenix_best_sample(
                pred_out,
                jname,
                item,
                nat_ents_map[k],
                args.protenix_samples,
                wt_res_heavy=wt_heavy_map.get(k),
                expected_entities=entity_count(base_inputs[k]),
            )
            if rec is not None:
                rec["sample_idx"] = si
                by_key[k].append(rec)

        per_enzyme = []
        for item in b1_foldable:
            k = item["anchor"]["key"]
            srecs = by_key.get(k, [])
            if not srecs:
                continue

            def _avg(field: str, pct: bool = False):
                vals = [float(x[field]) for x in srecs if x.get(field) is not None]
                if not vals:
                    return None
                return round(statistics.mean(vals) * (100.0 if pct else 1.0), 4 if not pct else 2)

            per_enzyme.append(
                {
                    "key": k,
                    "modality": item["anchor"]["modality"],
                    "anchor_type": item["anchor"]["anchor_type"],
                    "is_post_lmpnn": item["anchor"]["is_post_lmpnn"],
                    "samples": srecs,
                    "mean": {
                        "scTM": _avg("scTM"),
                        "scRMSD": _avg("scRMSD"),
                        "pkt_global": _avg("pkt_global"),
                        "pkt_local": _avg("pkt_local"),
                        "ligC": _avg("ligC"),
                        "lig_rmsd_pkt": _avg("lig_rmsd_pkt"),
                        "ipTM": _avg("ipTM"),
                        "motif_bb_global_rmsd": _avg("motif_bb_global_rmsd"),
                        "motif_bb_local_rmsd": _avg("motif_bb_local_rmsd"),
                        "motif_cb_global_rmsd": _avg("motif_cb_global_rmsd"),
                        "motif_lig_dist_mae": _avg("motif_lig_dist_mae"),
                        "motif_allatom_vs_wt_rmsd": _avg("motif_allatom_vs_wt_rmsd"),
                        "clash_free": _avg("clash_free", pct=True),
                        "pass_tm08": _avg("pass_tm08", pct=True),
                        "pass_motif15": _avg("pass_motif15", pct=True),
                        "pass_motif10": _avg("pass_motif10", pct=True),
                        "pass_lig3": _avg("pass_lig3", pct=True),
                        "pass_phys_strict": _avg("pass_phys_strict", pct=True),
                        "pass_catalytic_strict": _avg("pass_catalytic_strict", pct=True),
                    },
                }
            )

        summary = summarize_b1_protenix(
            per_enzyme, cond, args.fold_k, args.protenix_samples, round(time.monotonic() - t0, 1),
            expected_keys=[item["anchor"]["key"] for item in b1_foldable],
        )
        res_json.write_text(json.dumps({"summary": summary, "per_enzyme": per_enzyme}, indent=2) + "\n", encoding="utf-8")
        a = summary["all_foldable"]
        print(
            f"  -> [protenix:{cond}] n={a['n_enzymes']} ({a['n_structures']}) | "
            f"scTM={a['scTM']:.4f} pktG={a['pkt_global']:.3f}A motifBB={a['motif_bb_global_rmsd']:.3f}A "
            f"motifCB={a['motif_cb_global_rmsd']:.3f}A ligRMSD={a['lig_rmsd_pkt']:.3f}A "
            f"clashFree={a['clash_free']:.1f}% phys={a['pass_phys_strict']:.1f}% "
            f"catStrict={a['pass_catalytic_strict']:.1f}% ({summary['elapsed_s']}s)",
            flush=True,
        )


def _paired_diff_boot(map_a: dict[str, dict], map_b: dict[str, dict], metrics: list[str], seed: int = 20261208) -> dict:
    keys = sorted(set(map_a) & set(map_b))
    out = {}
    for met in metrics:
        va = [map_a[k][met] for k in keys if map_a[k].get(met) is not None and map_b[k].get(met) is not None]
        vb = [map_b[k][met] for k in keys if map_a[k].get(met) is not None and map_b[k].get(met) is not None]
        if va:
            out[met] = paired_bootstrap_ci(np.asarray(va, dtype=np.float64), np.asarray(vb, dtype=np.float64), n_boot=10000, seed=seed)
    return out


def _did_boot(
    a_lock: dict[str, dict],
    a_free: dict[str, dict],
    b_lock: dict[str, dict],
    b_free: dict[str, dict],
    metrics: list[str],
    seed: int = 20261208,
) -> dict:
    """Difference-in-Differences paired bootstrap: (a_lock - a_free) - (b_lock - b_free)."""
    keys = sorted(set(a_lock) & set(a_free) & set(b_lock) & set(b_free))
    out = {}
    for met in metrics:
        da, db = [], []
        for k in keys:
            vals = (a_lock[k].get(met), a_free[k].get(met), b_lock[k].get(met), b_free[k].get(met))
            if all(v is not None for v in vals):
                da.append(float(vals[0]) - float(vals[1]))
                db.append(float(vals[2]) - float(vals[3]))
        if da:
            out[met] = paired_bootstrap_ci(np.asarray(da, dtype=np.float64), np.asarray(db, dtype=np.float64), n_boot=10000, seed=seed)
    return out


def run_stage_summary(specs: list[dict], out_dir: Path) -> None:
    seq_dir = out_dir / "sequences"
    ptx_dir = out_dir / "protenix_k4"
    models = [sp["name"] for sp in specs]

    seq_sum: dict[str, dict] = {}
    seq_maps: dict[str, dict[str, dict]] = {}
    ptx_sum: dict[str, dict] = {}
    ptx_maps: dict[str, dict[str, dict]] = {}

    for m in models:
        for mode in ALL_MODES:
            cond = f"{m}__{mode}"
            sp_p = seq_dir / f"{cond}.json"
            if sp_p.is_file():
                d = json.loads(sp_p.read_text(encoding="utf-8"))
                seq_sum[cond] = d["summary"]
                seq_maps[cond] = {e["key"]: e for e in d["entries"]}
            pp_p = ptx_dir / f"{cond}.json"
            if pp_p.is_file():
                d = json.loads(pp_p.read_text(encoding="utf-8"))
                ptx_sum[cond] = summary_with_quality(d)
                ptx_maps[cond] = {e["key"]: e["mean"] for e in d["per_enzyme"]}

    seq_metrics = ["second_shell_recovery", "second_shell_polar_retention", "unfixed_pocket_recovery", "unfixed_chain_recovery"]
    ptx_metrics = [
        "scTM", "scRMSD", "pkt_global", "pkt_local",
        "motif_bb_global_rmsd", "motif_cb_global_rmsd", "motif_lig_dist_mae", "motif_allatom_vs_wt_rmsd",
        "ligC", "lig_rmsd_pkt", "ipTM", "clash_free", "pass_phys_strict", "pass_catalytic_strict",
    ]

    report = {
        "benchmark": "Road B-1 Controlled Attribution (2x Locked/Unlocked x AR/Stage1/Stage2/M5, Matched Decoding & K=4 3D)",
        "models": models,
        "sequence": seq_sum,
        "protenix_3d": ptx_sum,
        "q1_delta_inpaint_locked_minus_unlocked": {"sequence": {}, "protenix_3d": {}},
        "q1_did_vs_official_ar": {"sequence": {}, "protenix_3d": {}},
        "q2_stage2_minus_stage1_adapter": {"sequence": {}, "protenix_3d": {}},
        "q3_m5_minus_stage2_posttrain": {"sequence": {}, "protenix_3d": {}},
        "head_to_head_vs_official_ar": {"sequence": {}, "protenix_3d": {}},
    }

    # Q1a: Locked - Unlocked within each model
    for m in models:
        lk, ul = f"{m}__locked", f"{m}__unlocked"
        if lk in seq_maps and ul in seq_maps:
            report["q1_delta_inpaint_locked_minus_unlocked"]["sequence"][m] = _paired_diff_boot(seq_maps[lk], seq_maps[ul], seq_metrics)
        if lk in ptx_maps and ul in ptx_maps:
            report["q1_delta_inpaint_locked_minus_unlocked"]["protenix_3d"][m] = _paired_diff_boot(ptx_maps[lk], ptx_maps[ul], ptx_metrics)

    # Q1b: Difference-in-Differences vs Official AR
    if "official_ar__locked" in seq_maps and "official_ar__unlocked" in seq_maps:
        for m in models:
            if m == "official_ar":
                continue
            lk, ul = f"{m}__locked", f"{m}__unlocked"
            if lk in seq_maps and ul in seq_maps:
                report["q1_did_vs_official_ar"]["sequence"][m] = _did_boot(
                    seq_maps[lk], seq_maps[ul], seq_maps["official_ar__locked"], seq_maps["official_ar__unlocked"], seq_metrics
                )
    if "official_ar__locked" in ptx_maps and "official_ar__unlocked" in ptx_maps:
        for m in models:
            if m == "official_ar":
                continue
            lk, ul = f"{m}__locked", f"{m}__unlocked"
            if lk in ptx_maps and ul in ptx_maps:
                report["q1_did_vs_official_ar"]["protenix_3d"][m] = _did_boot(
                    ptx_maps[lk], ptx_maps[ul], ptx_maps["official_ar__locked"], ptx_maps["official_ar__unlocked"], ptx_metrics
                )

    # Q2 & Q3: Stage2 - Stage1 (Adapter) & M5 - Stage2 (Post-training) at identical decoding presets
    for sched in ("3p1", "8p2"):
        for mode in ALL_MODES:
            s1, s2, m5 = f"stage1_{sched}__{mode}", f"stage2_{sched}__{mode}", f"m5_{sched}__{mode}"
            tag = f"{sched}__{mode}"
            if s2 in seq_maps and s1 in seq_maps:
                report["q2_stage2_minus_stage1_adapter"]["sequence"][tag] = _paired_diff_boot(seq_maps[s2], seq_maps[s1], seq_metrics)
            if s2 in ptx_maps and s1 in ptx_maps:
                report["q2_stage2_minus_stage1_adapter"]["protenix_3d"][tag] = _paired_diff_boot(ptx_maps[s2], ptx_maps[s1], ptx_metrics)
            if m5 in seq_maps and s2 in seq_maps:
                report["q3_m5_minus_stage2_posttrain"]["sequence"][tag] = _paired_diff_boot(seq_maps[m5], seq_maps[s2], seq_metrics)
            if m5 in ptx_maps and s2 in ptx_maps:
                report["q3_m5_minus_stage2_posttrain"]["protenix_3d"][tag] = _paired_diff_boot(ptx_maps[m5], ptx_maps[s2], ptx_metrics)

    # Head-to-head vs Official AR (same mode: locked vs locked, unlocked vs unlocked)
    for mode in ALL_MODES:
        ar_c = f"official_ar__{mode}"
        for m in models:
            if m == "official_ar":
                continue
            cur_c = f"{m}__{mode}"
            if cur_c in seq_maps and ar_c in seq_maps:
                report["head_to_head_vs_official_ar"]["sequence"][cur_c] = _paired_diff_boot(seq_maps[cur_c], seq_maps[ar_c], seq_metrics)
            if cur_c in ptx_maps and ar_c in ptx_maps:
                report["head_to_head_vs_official_ar"]["protenix_3d"][cur_c] = _paired_diff_boot(ptx_maps[cur_c], ptx_maps[ar_c], ptx_metrics)

    out_p = out_dir / "road_b1_attribution_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Attr | summary] Wrote complete attribution report -> {out_p}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", default="all", choices=["seq", "protenix", "summary", "all"])
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--conditions", default=None, help="Explicit comma-separated <model>__<mode> list for protenix sharding")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--mcsa-manifest", type=Path, required=True)
    ap.add_argument("--ar-weights", type=Path, default=None)
    ap.add_argument("--stage1-weights", type=Path, default=None)
    ap.add_argument("--stage2-weights", type=Path, default=None)
    ap.add_argument("--m5-weights", type=Path, default=None)
    ap.add_argument("--preset-config", type=Path, default=None)
    ap.add_argument("--ism-wt-summary", type=Path, default=None)
    ap.add_argument("--ism-wt-inputs", type=Path, default=None)
    ap.add_argument("--wt-cif-dir", type=Path, default=None)
    ap.add_argument("--protenix-bin", type=Path, default=None)
    ap.add_argument("--protenix-root", type=Path, default=None)
    ap.add_argument("--torch-cache", type=Path, default=None)
    ap.add_argument("--second-shell-cutoff", type=float, default=6.5)
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--fold-k", type=int, default=4)
    ap.add_argument("--protenix-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--overwrite", action="store_true")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache, _ = build_road_b1_cache(
        args.panel, args.references, args.mcsa_manifest, second_shell_cutoff=args.second_shell_cutoff
    )
    specs = build_attribution_specs(args)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.stage in ("seq", "all"):
        run_stage_seq(args, specs, modes, cache, args.out_dir)
    if args.stage in ("protenix", "all"):
        run_stage_protenix(args, specs, modes, cache, args.out_dir)
    if args.stage in ("summary", "all"):
        run_stage_summary(specs, args.out_dir)


if __name__ == "__main__":
    main()
