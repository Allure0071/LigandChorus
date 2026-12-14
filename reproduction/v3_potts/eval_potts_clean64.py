#!/usr/bin/env python3
"""Eval v3.2 Clean-64 evaluation & val_v3 diversity calibration for V3-Potts (Run 1 & Run 2).

Strictly non-destructive to legacy directories and `/data_raid2/yxhuang/`; NEVER touches
sealed `EnzBench-Blind`. Outputs exclusively under `--out` (default
`/data_raid2/lyzhao/v33_potts_clean64_20261214`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import paired_bootstrap_ci, sequence_recovery_and_diversity
from ligandchorus.models import LigandChorusV3Base, load_checkpoint, verify_encoder_frozen
from ligandchorus.rl_rewards import tokens_to_sequence

assert hasattr(LigandChorusV3Base, "sample_potts_1shot"), "Expected V3-Potts repo build"

# Read-only imports of Clean-64 helpers AFTER `ligandchorus` is pinned to local REPO_ROOT.
TEAM_REPO = Path("/data_raid2/yxhuang/LigandChorus_v3")
TEAM_SCRIPTS = TEAM_REPO / "scripts"
sys.path.append(str(TEAM_SCRIPTS))
sys.path.append(str(TEAM_REPO))
from eval_road_b1_inpainting import build_road_b1_cache, score_inpainting_tokens, summarize_b1_seq_entries  # noqa: E402
from road_b1_quality import index_families, quality_report  # noqa: E402

if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

ENCODER_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")

DEV_PANEL = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl")
DEV_REFS = Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_references.jsonl")
DEV_B1_MANIFEST = Path("/data_raid2/yxhuang/road_b1_inpainting_20261208/road_b1_anchors_manifest.json")
DEV_WT_SUM_LEGACY = Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_mini_ism_v0.5.0_summary.json")

CAT_PANEL = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_panel.jsonl")
CAT_REFS = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_references.jsonl")
CAT_B1_MANIFEST = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/enzbench_catinpaint_anchors_manifest.json")
CAT_WT_SUM_LEGACY = Path("/data_raid2/yxhuang/enzbench_catinpaint_v1/protenix_wt_audit/protenix_mini_ism_v0.5.0_summary.json")

V2_ROOT = Path("/data_raid2/yxhuang/road_b1_clean_v2_20261214")
DEV_V2_INP = V2_ROOT / "dev_inputs_v2" / "protenix_inputs_v2.json"
CAT_V2_INP = V2_ROOT / "cat_inputs_v2" / "protenix_wt_inputs_v2.json"
TEAM_GATE_G1_SCORED = V2_ROOT / "scored_64"
OFFICIAL_EVAL_BATCH = Path("/data_raid2/yxhuang/p1_causal_and_rebalance_20261214/scripts/eval_batch_clean64.py")
PY_RLPT = Path("/data_raid2/lyzhao/envs/rlpt/bin/python")

CHECKPOINTS = {
    "v4_base_55k": Path("/data_raid2/yxhuang/v3_v4data_20261214/track_balanced55k_quotav1/stage2_v4_qv1_bal_55k/stage2_v4_last.pt"),
    "r1_potts_55k": Path("/data_raid2/lyzhao/v33_potts_20261214/stage2_potts_last.pt"),
    "r2_potts_reuse_55k": Path("/data_raid2/lyzhao/v33_potts_reuse_20261214/stage2_potts_last.pt"),
}

VARIANT_SPECS = [
    ("v4_base_55k__mode_a", "v4_base_55k", "mode_a"),
    ("r1_potts_55k__mode_a", "r1_potts_55k", "mode_a"),
    ("r1_potts_55k__mode_d", "r1_potts_55k", "mode_d"),
    ("r1_potts_55k__mode_e", "r1_potts_55k", "mode_e"),
    ("r2_potts_reuse_55k__mode_a", "r2_potts_reuse_55k", "mode_a"),
    ("r2_potts_reuse_55k__mode_d", "r2_potts_reuse_55k", "mode_d"),
    ("r2_potts_reuse_55k__mode_e", "r2_potts_reuse_55k", "mode_e"),
]

TEAM_G1_BASELINES = [
    "official_ar",
    "stage2_3p1",
    "m5_3p1",
    "v31_stage2_3p1",
    "v31_m5_3p1",
]


def sample_variant_tokens(
    model,
    kind: str,
    rec: dict,
    device: torch.device,
    mode_kind: str,
    inside: float,
    outside: float,
    *,
    samples: int,
    seed: int,
    full_fixed_positions: list[int] | None = None,
    fixed_token_map: dict[int, int] | None = None,
    encoded_override=None,
    features_override=None,
) -> torch.Tensor:
    """Sample `[samples, L]` tokens under Mode A (Unary 3+1), Mode D (Potts 1-shot), or Mode E."""
    feat = features_override if features_override is not None else structure_to_feature_dict(rec, device, include_ctx48=(kind == "v3_stage2"))
    mask = feat["mask"]
    design = (mask.bool() & feat["chain_mask"].bool()).clone()
    ft = None
    if full_fixed_positions:
        L = design.shape[1]
        valid_fixed = [int(p) for p in full_fixed_positions if 0 <= int(p) < L]
        if valid_fixed:
            ft = torch.full((1, L), 20, dtype=torch.long, device=device)
            for pos in valid_fixed:
                ft[0, pos] = int(fixed_token_map[pos])
            design[:, valid_fixed] = False

    with torch.inference_mode():
        enc = encoded_override if encoded_override is not None else model.encode(feat)
        if mode_kind == "mode_a":
            return model.sample_v2(
                enc, mask, design,
                samples=samples, inside=inside, outside=outside,
                rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0,
                use_bf16=True, use_potts=False, seed=seed, fixed_tokens=ft,
            )
        if mode_kind == "mode_d":
            return model.sample_potts_1shot(
                enc, mask, design,
                samples=samples, inside=inside, outside=outside,
                num_sweeps=200, temperature_init=1.0, dt=0.1,
                use_bf16=True, seed=seed, fixed_tokens=ft,
            )
        if mode_kind == "mode_e":
            return model.sample_v2(
                enc, mask, design,
                samples=samples, inside=inside, outside=outside,
                rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0,
                use_bf16=True, use_potts=True, potts_sweeps=20, potts_dt=0.1,
                potts_temp_init=max(float(outside), 0.30), seed=seed, fixed_tokens=ft,
            )
    raise ValueError(f"Unknown mode_kind={mode_kind}")


def _to_device_feat(feat: dict, device: torch.device | str) -> dict:
    out = {}
    for k, v in feat.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif isinstance(v, tuple):
            out[k] = tuple(t.to(device) if torch.is_tensor(t) else t for t in v)
        else:
            out[k] = v
    return out


@torch.inference_mode()
def run_stage0_calibration(out_dir: Path, device: torch.device, *, val_n: int = 60, val_k: int = 4) -> dict:
    """Gate-0 frozen encoder check + val_v3 diversity calibration for Mode D and Mode E."""
    cal_path = out_dir / "calibration_valv3.json"
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        print(f"[Stage 0] Reusing cached {cal_path}", flush=True)
        return cal

    print("=== Stage 0: Gate-0 Verify + val_v3 Diversity Calibration ===", flush=True)
    ref_enc = torch.load(ENCODER_WEIGHTS, map_location="cpu", weights_only=True)
    gate0 = {}
    for ck_name, ck_path in CHECKPOINTS.items():
        model, _ = load_checkpoint(ck_path, device)
        frozen_ok = verify_encoder_frozen(model, ref_enc)
        gate0[ck_name] = bool(frozen_ok)
        print(f"  [Gate-0] {ck_name:20s}: encoder_bitwise_unchanged={frozen_ok}", flush=True)
        if not frozen_ok:
            raise RuntimeError(f"Gate-0 failed on {ck_name}: encoder modified!")
        del model
    torch.cuda.empty_cache()

    all_rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    pick_idx = [int(i * len(all_rows) / val_n) for i in range(val_n)]
    rows = [all_rows[i] for i in pick_idx]
    val_items = []
    for i, r in enumerate(rows):
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        tcl = torch.tensor(r["target_chain_labels"], dtype=torch.long, device=device)
        sm = feat["mask"].bool() & torch.isin(feat["chain_labels"], tcl) & (feat["S"] >= 0) & (feat["S"] < 20)
        chain_idx = torch.nonzero(sm[0], as_tuple=False).flatten()
        g2l = {int(gp): li for li, gp in enumerate(chain_idx.tolist())}
        local_pkt = [g2l[int(p)] for p in r["pocket_positions_global"] if int(p) in g2l]
        val_items.append({
            "idx": i,
            "key": r["key"],
            "feat_cpu": _to_device_feat(feat, "cpu"),
            "chain_idx_cpu": chain_idx.cpu(),
            "nat_local": feat["S"][0, chain_idx].cpu().numpy(),
            "local_pkt": local_pkt,
        })

    def eval_val_grid(model, kind: str, mode_kind: str, pairs: list[tuple[float, float]]) -> list[dict]:
        encs = []
        for it in val_items:
            feat = _to_device_feat(it["feat_cpu"], device)
            enc = model.encode(feat)
            encs.append((feat, enc))
        res = []
        for ins, outs in pairs:
            pkt_divs, chn_divs, pkt_recs = [], [], []
            for it, (feat, enc) in zip(val_items, encs):
                tok = sample_variant_tokens(
                    model, kind, {}, device, mode_kind, ins, outs,
                    samples=val_k, seed=it["idx"], encoded_override=enc, features_override=feat,
                )
                tok_sub = tok.detach().cpu().numpy()[:, it["chain_idx_cpu"].numpy()]
                m = sequence_recovery_and_diversity(tok_sub, it["nat_local"], it["local_pkt"])
                chn_divs.append(m["chain_diversity"])
                if "pocket_diversity" in m:
                    pkt_divs.append(m["pocket_diversity"])
                    pkt_recs.append(m["pocket_recovery"])
            res.append({
                "inside": ins,
                "outside": outs,
                "pkt_div": round(float(statistics.mean(pkt_divs)), 5),
                "chn_div": round(float(statistics.mean(chn_divs)), 5),
                "pkt_rec": round(float(statistics.mean(pkt_recs)), 5),
            })
        return res

    r1_model, r1_kind = load_checkpoint(CHECKPOINTS["r1_potts_55k"], device)
    target_row = eval_val_grid(r1_model, r1_kind, "mode_a", [(0.30, 0.36)])[0]
    t_pkt, t_chn = target_row["pkt_div"], target_row["chn_div"]
    print(f"  [Target r1 Mode A (0.30/0.36)] pkt_div={t_pkt*100:.2f}% chn_div={t_chn*100:.2f}% pkt_rec={target_row['pkt_rec']*100:.2f}%", flush=True)

    grid_d = [(x, round(x + 0.05, 2)) for x in (0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26)]
    grid_e = [(x, round(x + 0.06, 2)) for x in (0.18, 0.20, 0.22, 0.24, 0.26, 0.28)]

    def pick_best(rows_grid: list[dict]) -> dict:
        for row in rows_grid:
            row["gap_sum"] = round(abs(row["pkt_div"] - t_pkt) + abs(row["chn_div"] - t_chn), 5)
            row["pkt_gap_pp"] = round((row["pkt_div"] - t_pkt) * 100.0, 2)
            row["chn_gap_pp"] = round((row["chn_div"] - t_chn) * 100.0, 2)
        return min(rows_grid, key=lambda r: r["gap_sum"])

    cal_selected = {
        "v4_base_55k__mode_a": {"inside": 0.30, "outside": 0.36, "source": "v3_m5_strict_3p1"},
        "r1_potts_55k__mode_a": target_row,
        "r2_potts_reuse_55k__mode_a": {"inside": 0.30, "outside": 0.36, "source": "v3_m5_strict_3p1"},
    }
    grids = {}

    for mode_k, gpairs in (("mode_d", grid_d), ("mode_e", grid_e)):
        g_r1 = eval_val_grid(r1_model, r1_kind, mode_k, gpairs)
        best_r1 = pick_best(g_r1)
        vkey = f"r1_potts_55k__{mode_k}"
        cal_selected[vkey] = best_r1
        grids[vkey] = g_r1
        print(f"  [Cal {vkey:24s}] best=({best_r1['inside']}/{best_r1['outside']}) pkt_div={best_r1['pkt_div']*100:.2f}% ({best_r1['pkt_gap_pp']:+.2f}pp) chn_div={best_r1['chn_div']*100:.2f}% ({best_r1['chn_gap_pp']:+.2f}pp)", flush=True)
    del r1_model
    torch.cuda.empty_cache()

    r2_model, r2_kind = load_checkpoint(CHECKPOINTS["r2_potts_reuse_55k"], device)
    for mode_k, gpairs in (("mode_d", grid_d), ("mode_e", grid_e)):
        g_r2 = eval_val_grid(r2_model, r2_kind, mode_k, gpairs)
        best_r2 = pick_best(g_r2)
        vkey = f"r2_potts_reuse_55k__{mode_k}"
        cal_selected[vkey] = best_r2
        grids[vkey] = g_r2
        print(f"  [Cal {vkey:24s}] best=({best_r2['inside']}/{best_r2['outside']}) pkt_div={best_r2['pkt_div']*100:.2f}% ({best_r2['pkt_gap_pp']:+.2f}pp) chn_div={best_r2['chn_div']*100:.2f}% ({best_r2['chn_gap_pp']:+.2f}pp)", flush=True)
    del r2_model
    torch.cuda.empty_cache()

    cal = {
        "gate0_encoder_frozen": gate0,
        "val_n": val_n,
        "val_k": val_k,
        "target": target_row,
        "selected": cal_selected,
        "grids": grids,
    }
    cal_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    return cal


def load_clean64_context() -> dict:
    dev_cache, _ = build_road_b1_cache(DEV_PANEL, DEV_REFS, DEV_B1_MANIFEST, second_shell_cutoff=6.5)
    cat_cache, _ = build_road_b1_cache(CAT_PANEL, CAT_REFS, CAT_B1_MANIFEST, second_shell_cutoff=6.5)

    dev_wt_s = json.loads(DEV_WT_SUM_LEGACY.read_text(encoding="utf-8"))
    dev_fold30 = {x["key"] for x in dev_wt_s["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80}
    cat_wt_s = json.loads(CAT_WT_SUM_LEGACY.read_text(encoding="utf-8"))
    cat_fold40 = {x["key"] for x in cat_wt_s["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80}

    dev_v2_inp = {j["name"]: j for j in json.loads(DEV_V2_INP.read_text(encoding="utf-8"))}
    cat_v2_inp = {j["name"]: j for j in json.loads(CAT_V2_INP.read_text(encoding="utf-8"))}

    dev_clean = [it for it in dev_cache if it["anchor"]["key"] in dev_fold30 and it["anchor"]["key"] in dev_v2_inp]
    cat_clean = [it for it in cat_cache if it["anchor"]["key"] in cat_fold40 and it["anchor"]["key"] in cat_v2_inp]
    assert len(dev_clean) + len(cat_clean) == 64, f"Expected 64 families, got {len(dev_clean)}+{len(cat_clean)}"
    return {"dev_clean": dev_clean, "cat_clean": cat_clean}


def run_stage1_sequences(out_dir: Path, cal: dict, device: torch.device, *, seq_samples: int = 10, seed_base: int = 20261208) -> dict:
    """Generate K=10 sequences on Clean-64 across all 7 variants x {locked, unlocked}."""
    print("\n=== Stage 1: Clean-64 Sequence Generation (7 variants x 2 modes, K=10) ===", flush=True)
    ctx = load_clean64_context()
    seq_summary = {}
    loaded = {}

    for vname, ck_name, mode_kind in VARIANT_SPECS:
        t_cfg = cal["selected"][vname]
        ins, outs = float(t_cfg["inside"]), float(t_cfg["outside"])
        for panel_tag, items in (("dev", ctx["dev_clean"]), ("cat", ctx["cat_clean"])):
            panel_seq_dir = out_dir / "sequences" / panel_tag
            panel_seq_dir.mkdir(parents=True, exist_ok=True)
            for mode in ("locked", "unlocked"):
                cond = f"{vname}__{mode}"
                out_p = panel_seq_dir / f"{cond}.json"
                if out_p.is_file():
                    data = json.loads(out_p.read_text(encoding="utf-8"))
                    seq_summary.setdefault(cond, {})[panel_tag] = data["summary"]
                    print(f"[Seq] Reusing {panel_tag}/{out_p.name}", flush=True)
                    continue

                if ck_name not in loaded:
                    loaded.clear()
                    torch.cuda.empty_cache()
                    loaded[ck_name] = load_checkpoint(CHECKPOINTS[ck_name], device)
                model, kind = loaded[ck_name]
                locked = mode == "locked"
                t0 = time.monotonic()
                per_entry = []
                for item in items:
                    seed = seed_base + int(item["idx"])
                    tok_full = sample_variant_tokens(
                        model, kind, item["rec"], device, mode_kind, ins, outs,
                        samples=seq_samples, seed=seed,
                        full_fixed_positions=item["full_fixed"] if locked else None,
                        fixed_token_map=item["fixed_tok_map"] if locked else None,
                    )
                    tok_sub = tok_full.detach().cpu().numpy()[:, item["ch_idx"]]
                    anchor = item["anchor"]
                    metrics = score_inpainting_tokens(tok_sub, item["native_tok"], anchor, require_locked=locked)
                    seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
                    per_entry.append({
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
                    })
                summary = summarize_b1_seq_entries(per_entry, f"{vname} ({ins}/{outs}) [{mode}]", round(time.monotonic() - t0, 1))
                out_p.write_text(json.dumps({"summary": summary, "entries": per_entry}, indent=2) + "\n", encoding="utf-8")
                seq_summary.setdefault(cond, {})[panel_tag] = summary
                a = summary["all_anchors"]
                if locked and a["anchor_lock_rate"] < 1.0 - 1e-12:
                    raise AssertionError(f"Lock violation on {panel_tag}/{cond}: {a['anchor_lock_rate']}")
                print(
                    f"  -> [{panel_tag}/{cond:34s}] lock={a['anchor_lock_rate']*100:5.1f}% "
                    f"2nd={a['second_shell_recovery_mean']*100:5.2f}% "
                    f"uPkt={a['unfixed_pocket_recovery_mean']*100:5.2f}% "
                    f"div={a['unfixed_pocket_diversity_mean']*100:5.2f}% "
                    f"uChn={a['unfixed_chain_recovery_mean']*100:5.2f}% ({summary['elapsed_s']}s)",
                    flush=True,
                )

    loaded.clear()
    torch.cuda.empty_cache()
    (out_dir / "seq_screen_summary.json").write_text(json.dumps(seq_summary, indent=2) + "\n", encoding="utf-8")
    return seq_summary


def _boot_diff(a: np.ndarray, b: np.ndarray) -> dict:
    r = paired_bootstrap_ci(a, b, n_boot=20000, seed=20261214)
    return {
        "n": r["n"],
        "pp": round(r["mean_delta"], 2),
        "low": round(r["ci95"][0], 2),
        "high": round(r["ci95"][1], 2),
        "sig_p05": r["sig_p05"],
        "wins": r["wins"],
        "ties": r["ties"],
        "losses": r["losses"],
    }


def generate_clean64_report(out_dir: Path, *, tag: str = "final") -> dict:
    """Aggregate Clean-64 Protenix scores with Eval v3.2 20,000-resample paired bootstrap."""
    scored_dir = out_dir / "scored_64"
    pooled = {}
    for p in sorted(scored_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pooled[d["condition"]] = index_families(d["per_enzyme"])
    for bname in TEAM_G1_BASELINES:
        for mode in ("locked", "unlocked"):
            bp = TEAM_GATE_G1_SCORED / f"{bname}__{mode}.json"
            if bp.is_file():
                d = json.loads(bp.read_text(encoding="utf-8"))
                pooled[d["condition"]] = index_families(d["per_enzyme"])

    if "official_ar__locked" not in pooled:
        raise RuntimeError("Missing official_ar__locked baseline in Gate G1 archive")
    expected_keys = sorted(pooled["official_ar__locked"].keys())
    qrep = quality_report(pooled, k=4, trajectories=5, expected_keys=expected_keys)
    fk = qrep["family_keys"]

    def family_metrics(cond_map: dict, keys: list[str]) -> dict[str, np.ndarray]:
        out = {m: [] for m in ("top1", "equal5", "majority", "top1_ma", "equal5_ma", "scTM", "pkt_global", "ligC", "clash_free", "motif_bb_local_rmsd")}
        for k in keys:
            srecs = cond_map[k]["samples"]
            out["top1"].append(100.0 * statistics.mean(float(s["pass_catalytic_strict"]) for s in srecs))
            shares = [statistics.mean(float(r["passed"]) for r in s["trajectory_audit"]) for s in srecs]
            out["equal5"].append(100.0 * statistics.mean(shares))
            out["majority"].append(100.0 * statistics.mean(float(sh > 0.5) for sh in shares))
            out["top1_ma"].append(100.0 * statistics.mean(float(s["pass_catalytic_strict_metal_aware"]) for s in srecs))
            shares_ma = [statistics.mean(float(r["passed_metal_aware"]) for r in s["trajectory_audit"]) for s in srecs]
            out["equal5_ma"].append(100.0 * statistics.mean(shares_ma))
            out["scTM"].append(statistics.mean(float(s["scTM"]) for s in srecs))
            out["pkt_global"].append(statistics.mean(float(s["pkt_global"]) for s in srecs))
            out["ligC"].append(statistics.mean(float(s["ligC"]) for s in srecs))
            out["clash_free"].append(100.0 * statistics.mean(float(s["clash_free"]) for s in srecs))
            out["motif_bb_local_rmsd"].append(statistics.mean(float(s["motif_bb_local_rmsd"]) for s in srecs))
        return {m: np.asarray(v, dtype=np.float64) for m, v in out.items()}

    subsets = {
        "clean_64": expected_keys,
        "aligned_only": sorted(fk["aligned"]),
    }
    ordered_conds = [f"{b}__{m}" for b in TEAM_G1_BASELINES for m in ("locked", "unlocked") if f"{b}__{m}" in pooled]
    ordered_conds += [f"{v[0]}__{m}" for v in VARIANT_SPECS for m in ("locked", "unlocked") if f"{v[0]}__{m}" in pooled]

    report = {"tag": tag, "quality": qrep, "subsets": {}}
    lines = [f"# Clean-64 Eval v3.2 Report ({tag}) | aligned={len(fk['aligned'])} mismatch={len(fk['mismatch'])}\n"]

    for sname, skeys in subsets.items():
        if not skeys:
            continue
        m_by = {c: family_metrics(pooled[c], skeys) for c in ordered_conds}
        means = {
            c: {m: round(float(arr.mean()), 4 if m in ("scTM", "pkt_global", "ligC", "motif_bb_local_rmsd") else 2) for m, arr in m_by[c].items()}
            for c in ordered_conds
        }
        contrasts = {}
        for metric in ("equal5", "top1", "majority", "equal5_ma"):
            cmap = {}
            for vname, _, _ in VARIANT_SPECS:
                cl = f"{vname}__locked"
                cu = f"{vname}__unlocked"
                if cl in m_by:
                    for bname in ("official_ar__locked", "stage2_3p1__locked", "m5_3p1__locked", "v4_base_55k__mode_a__locked"):
                        if bname in m_by and bname != cl:
                            cmap[f"{cl}__minus__{bname}"] = _boot_diff(m_by[cl][metric], m_by[bname][metric])
                if cu in m_by and cl in m_by and "v4_base_55k__mode_a__locked" in m_by and "v4_base_55k__mode_a__unlocked" in m_by and vname != "v4_base_55k__mode_a":
                    dl = m_by[cl][metric] - m_by["v4_base_55k__mode_a__locked"][metric]
                    du = m_by[cu][metric] - m_by["v4_base_55k__mode_a__unlocked"][metric]
                    cmap[f"{vname}__lock_interaction_vs_v4_base"] = _boot_diff(dl, du)
            for run_tag in ("r1_potts_55k", "r2_potts_reuse_55k"):
                for mk in ("mode_d", "mode_e"):
                    for mode in ("locked", "unlocked"):
                        ca, cb = f"{run_tag}__{mk}__{mode}", f"{run_tag}__mode_a__{mode}"
                        if ca in m_by and cb in m_by:
                            cmap[f"{ca}__minus__{cb}"] = _boot_diff(m_by[ca][metric], m_by[cb][metric])
            for mk in ("mode_a", "mode_d", "mode_e"):
                for mode in ("locked", "unlocked"):
                    ca, cb = f"r2_potts_reuse_55k__{mk}__{mode}", f"r1_potts_55k__{mk}__{mode}"
                    if ca in m_by and cb in m_by:
                        cmap[f"{ca}__minus__{cb}"] = _boot_diff(m_by[ca][metric], m_by[cb][metric])
            contrasts[metric] = cmap
        report["subsets"][sname] = {"n": len(skeys), "means": means, "contrasts": contrasts}

        lines.append(f"\n## {sname} (n={len(skeys)})")
        for c in ordered_conds:
            mm = means[c]
            lines.append(
                f"  {c:38s} | eq5={mm['equal5']:5.2f}% top1={mm['top1']:5.2f}% maj={mm['majority']:5.2f}% "
                f"eq5_ma={mm['equal5_ma']:5.2f}% | scTM={mm['scTM']:.3f} pktG={mm['pkt_global']:.2f}A ligC={mm['ligC']:.2f}A clashFree={mm['clash_free']:5.1f}%"
            )
        lines.append("  -- Key Contrasts (equal5, 20k paired bootstrap 95% CI) --")
        for ck, val in contrasts["equal5"].items():
            sig = "*" if val["sig_p05"] else " "
            lines.append(f"  {sig} {ck:58s}: {val['pp']:+6.2f} pp [{val['low']:+6.2f}, {val['high']:+6.2f}] ({val['wins']}/{val['ties']}/{val['losses']})")

    (out_dir / f"clean64_report_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_txt = "\n".join(lines) + "\n"
    (out_dir / f"clean64_summary_{tag}.txt").write_text(summary_txt, encoding="utf-8")
    print(summary_txt, flush=True)
    return report


def run_wave_fold_score(out_dir: Path, mode: str, chunk_size: int) -> None:
    specs = [{"name": v[0], "ckpt": str(CHECKPOINTS[v[1]]), "modes": [mode]} for v in VARIANT_SPECS]
    spec_path = out_dir / f"specs_{mode}.json"
    spec_path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    cmd = [
        str(PY_RLPT), "-u", str(OFFICIAL_EVAL_BATCH),
        "--models-json", str(spec_path),
        "--out-dir", str(out_dir),
        "--fold-k", "4",
        "--protenix-samples", "5",
        "--chunk-size", str(chunk_size),
    ]
    print(f"\n=== Launching Official Eval v3.2 Fold+Score ({mode}) ===", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_batch_clean64.py ({mode}) failed with rc={proc.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("/data_raid2/lyzhao/v33_potts_clean64_20261214"))
    ap.add_argument("--stage", choices=("seq", "fold_score", "report", "all"), required=True)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--gpu-id", type=int, default=2)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_id))
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.stage in ("seq", "all"):
        cal = run_stage0_calibration(args.out, device)
        run_stage1_sequences(args.out, cal, device)
    if args.stage in ("fold_score", "all"):
        run_wave_fold_score(args.out, "locked", args.chunk_size)
        generate_clean64_report(args.out, tag="wave1_locked")
        run_wave_fold_score(args.out, "unlocked", args.chunk_size)
        generate_clean64_report(args.out, tag="final")
    elif args.stage == "report":
        has_un = any((args.out / "scored_64").glob("*__unlocked.json"))
        generate_clean64_report(args.out, tag="final" if has_un else "wave1_locked")


if __name__ == "__main__":
    main()
