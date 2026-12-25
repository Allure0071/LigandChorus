#!/usr/bin/env python3
"""Clean-64 dual-referee True-Holo evaluation companion using SimpleFold2-850M.

Reuses the exact Clean-64 Eval v3.2 context and all-atom catalytic geometry
scorer (`eval_batch_clean64.load_clean64_context` and `eval_b1_protenix_best_sample`)
read-only, writing all outputs strictly under `--out-root` (never touching teammate
directories or Blind-65).

Modes:
  - wt:      Fold & score all 64 Clean-64 WT sequences (24 Dev + 40 CatInpaint).
  - eval:    Fold & score one condition (`--cond <model>__<mode>`) using the exact
             same K=4 sequence files (`<seq-dir>/{dev,cat}/<cond>.json`) evaluated by
             Protenix-Mini-ISM.
  - compare: Pairwise dual-referee comparison (Protenix vs SimpleFold2) across all
             64 families (and aligned 63 excluding dev_4m7t) with 20,000-resample
             paired bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_road_a_simplefold2 import (
    find_simplefold2_cif,
    protenix_entry_to_of3_query,
    run_simplefold2_predict,
    write_json,
)
from ligandchorus.evaluation import paired_bootstrap_ci


def _load_clean64_modules(team_clean64_scripts: Path, team_v3_scripts: Path):
    for p in (team_v3_scripts, team_clean64_scripts):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import eval_batch_clean64 as ebc

    return ebc


def _fam_eq5(fam: dict, field: str = "passed") -> float:
    return statistics.mean(
        statistics.mean(float(bool(r[field])) for r in s["trajectory_audit"])
        for s in fam["samples"]
    )


def _fam_mean(fam: dict, field: str) -> float | None:
    vals = [float(s[field]) for s in fam["samples"] if s.get(field) is not None]
    return statistics.mean(vals) if vals else None


def _summarize_condition(per_fam: list[dict]) -> dict[str, Any]:
    aligned63 = [f for f in per_fam if f["key"] != "dev_4m7t"]
    n_lig0 = sum(
        1
        for f in per_fam
        for s in f["samples"]
        if any(int(r.get("predicted_atoms", 0)) == 0 for r in s.get("trajectory_audit", []))
    )

    def _pct(rows: list[dict], fn) -> float | None:
        vals = [fn(f) for f in rows]
        vals = [v for v in vals if v is not None]
        return round(100.0 * statistics.mean(vals), 2) if vals else None

    def _avg(rows: list[dict], field: str) -> float | None:
        vals = [_fam_mean(f, field) for f in rows]
        vals = [v for v in vals if v is not None]
        return round(statistics.mean(vals), 4) if vals else None

    return {
        "n_families": len(per_fam),
        "n_samples_total": sum(len(f["samples"]) for f in per_fam),
        "n_missing_ligand_atoms": n_lig0,
        "cat_strict_pct": _pct(per_fam, lambda f: _fam_eq5(f, "passed")),
        "cat_strict_aligned63_pct": _pct(aligned63, lambda f: _fam_eq5(f, "passed")),
        "cat_strict_ma_pct": _pct(per_fam, lambda f: _fam_eq5(f, "passed_metal_aware")),
        "cat_strict_ma_aligned63_pct": _pct(aligned63, lambda f: _fam_eq5(f, "passed_metal_aware")),
        "clash_free_pct": _pct(per_fam, lambda f: _fam_mean(f, "clash_free")),
        "pass_tm08_pct": _pct(per_fam, lambda f: _fam_mean(f, "pass_tm08")),
        "pass_motif15_pct": _pct(per_fam, lambda f: _fam_mean(f, "pass_motif15")),
        "pass_lig3_pct": _pct(per_fam, lambda f: _fam_mean(f, "pass_lig3")),
        "pass_phys_strict_pct": _pct(per_fam, lambda f: _fam_mean(f, "pass_phys_strict")),
        "mean_scTM": _avg(per_fam, "scTM"),
        "mean_scRMSD": _avg(per_fam, "scRMSD"),
        "mean_pkt_global": _avg(per_fam, "pkt_global"),
        "mean_motif_bb_global": _avg(per_fam, "motif_bb_global_rmsd"),
        "mean_motif_cb_global": _avg(per_fam, "motif_cb_global_rmsd"),
        "mean_lig_rmsd_pkt": _avg(per_fam, "lig_rmsd_pkt"),
    }


def _load_sf2_wt_heavy(ebc, ctx: dict, wt_root: Path, seed: int) -> tuple[dict, dict]:
    wt_dev, wt_cat = {}, {}
    for panel_tag, items, target in (
        ("dev", ctx["dev_clean"], wt_dev),
        ("cat", ctx["cat_clean"], wt_cat),
    ):
        pdir = wt_root / panel_tag
        for it in items:
            k = it["anchor"]["key"]
            cif = find_simplefold2_cif(pdir, k, seed)
            if cif is not None:
                target[k] = ebc.parse_cif_backbone_and_heavy(cif)[1]
    return wt_dev, wt_cat


def compare_clean64_dual(
    ptx_a: dict,
    ptx_b: dict,
    sf2_a: dict,
    sf2_b: dict,
    *,
    wt_sf2_keys: set[str] | None = None,
    n_boot: int = 20000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Compare B minus A on Clean-64 under Protenix-Mini-ISM (Equal5) and SimpleFold2-850M."""
    idx_pa = {f["key"]: f for f in ptx_a["per_enzyme"]}
    idx_pb = {f["key"]: f for f in ptx_b["per_enzyme"]}
    idx_sa = {f["key"]: f for f in sf2_a["per_enzyme"]}
    idx_sb = {f["key"]: f for f in sf2_b["per_enzyme"]}
    all_keys = sorted(set(idx_pa) & set(idx_pb) & set(idx_sa) & set(idx_sb))
    aligned63 = [k for k in all_keys if k != "dev_4m7t"]

    metrics_spec = [
        ("cat_strict_pct", True, lambda f: 100.0 * _fam_eq5(f, "passed")),
        ("cat_strict_ma_pct", True, lambda f: 100.0 * _fam_eq5(f, "passed_metal_aware")),
        ("clash_free_pct", True, lambda f: 100.0 * _fam_mean(f, "clash_free")),
        ("pass_phys_strict_pct", True, lambda f: 100.0 * _fam_mean(f, "pass_phys_strict")),
        ("scTM", True, lambda f: _fam_mean(f, "scTM")),
        ("pkt_global", False, lambda f: _fam_mean(f, "pkt_global")),
        ("motif_bb_global_rmsd", False, lambda f: _fam_mean(f, "motif_bb_global_rmsd")),
        ("lig_rmsd_pkt", False, lambda f: _fam_mean(f, "lig_rmsd_pkt")),
    ]

    def _run_subset(keys: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mname, higher_better, fn in metrics_spec:
            valid = []
            for k in keys:
                vals = (fn(idx_pa[k]), fn(idx_pb[k]), fn(idx_sa[k]), fn(idx_sb[k]))
                if all(v is not None and np.isfinite(v) for v in vals):
                    valid.append((k, *vals))
            if not valid:
                continue
            pa = [x[1] for x in valid]
            pb = [x[2] for x in valid]
            sa = [x[3] for x in valid]
            sb = [x[4] for x in valid]
            rp = paired_bootstrap_ci(pb, pa, n_boot=n_boot, seed=seed)
            rs = paired_bootstrap_ci(sb, sa, n_boot=n_boot, seed=seed)
            sgn = 1.0 if higher_better else -1.0
            pd, sd = sgn * rp["mean_delta"], sgn * rs["mean_delta"]
            if rp["sig_p05"] and rs["sig_p05"]:
                verdict = "consistent_improve" if (pd > 0 and sd > 0) else ("consistent_regress" if (pd < 0 and sd < 0) else "referee_disagreement")
            elif (rp["sig_p05"] and pd * sd < 0) or (rs["sig_p05"] and pd * sd < 0):
                verdict = "referee_disagreement"
            elif rp["sig_p05"] or rs["sig_p05"]:
                verdict = "single_referee_only"
            else:
                verdict = "neutral"
            out[mname] = {
                "n": len(valid),
                "protenix_mini_ism": {"mean_a": round(float(np.mean(pa)), 4), "mean_b": round(float(np.mean(pb)), 4), **rp},
                "simplefold2_850m": {"mean_a": round(float(np.mean(sa)), 4), "mean_b": round(float(np.mean(sb)), 4), **rs},
                "verdict": verdict,
            }
        return {"n": len(keys), "metrics": out}

    res: dict[str, Any] = {
        "cond_a": ptx_a.get("condition", "a"),
        "cond_b": ptx_b.get("condition", "b"),
        "n_boot": n_boot,
        "seed": seed,
        "confidence_blending": False,
        "all_64": _run_subset(all_keys),
        "aligned_63": _run_subset(aligned63),
    }
    if wt_sf2_keys is not None:
        wb = [k for k in all_keys if k in wt_sf2_keys]
        res["wt_both"] = _run_subset(wb)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-64 SimpleFold2-850M dual-referee evaluator")
    ap.add_argument("--mode", choices=["wt", "eval", "compare"], required=True)
    ap.add_argument("--out-root", type=Path, default=Path(os.environ.get("CLEAN64_SF2_OUT", "")))
    ap.add_argument("--cond", default="", help="Condition name like v42_m5_1__locked")
    ap.add_argument("--seq-dir", type=Path, default=None, help="Directory containing dev/ and cat/ sequence JSONs")
    ap.add_argument("--fold-k", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sf2-bin", default=os.environ.get("SIMPLEFOLD2_BIN", "simplefold2"))
    ap.add_argument("--model-dir", default=os.environ.get("SIMPLEFOLD2_MODEL", ""))
    ap.add_argument("--esmc-dir", default=os.environ.get("SIMPLEFOLD2_ESMC", ""))
    ap.add_argument("--e1-dir", default=os.environ.get("SIMPLEFOLD2_E1", ""))
    ap.add_argument("--cache-dir", default=os.environ.get("SIMPLEFOLD2_CACHE", ""))
    ap.add_argument("--team-clean64-scripts", type=Path, default=Path(os.environ.get("TEAM_CLEAN64_SCRIPTS", "/data_raid2/yxhuang/p1_causal_and_rebalance_20261214/scripts")))
    ap.add_argument("--team-v3-scripts", type=Path, default=Path(os.environ.get("TEAM_V3_SCRIPTS", "/data_raid2/yxhuang/LigandChorus_v3/scripts")))
    # compare args
    ap.add_argument("--ptx-a", type=Path, default=None)
    ap.add_argument("--ptx-b", type=Path, default=None)
    ap.add_argument("--sf2-a", type=Path, default=None)
    ap.add_argument("--sf2-b", type=Path, default=None)
    ap.add_argument("--wt-audit", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "compare":
        for p in (args.ptx_a, args.ptx_b, args.sf2_a, args.sf2_b):
            if p is None or not p.is_file():
                raise FileNotFoundError(f"compare requires valid --ptx-a/--ptx-b/--sf2-a/--sf2-b, got {p}")
        wt_keys = None
        if args.wt_audit and args.wt_audit.is_file():
            wt_keys = set(json.loads(args.wt_audit.read_text(encoding="utf-8")).get("wt_foldable_keys", []))
        rep = compare_clean64_dual(
            json.loads(args.ptx_a.read_text(encoding="utf-8")),
            json.loads(args.ptx_b.read_text(encoding="utf-8")),
            json.loads(args.sf2_a.read_text(encoding="utf-8")),
            json.loads(args.sf2_b.read_text(encoding="utf-8")),
            wt_sf2_keys=wt_keys,
        )
        if args.out_json:
            write_json(args.out_json, rep)
        print(json.dumps({"cond_a": rep["cond_a"], "cond_b": rep["cond_b"], "all_64": rep["all_64"]}, indent=2))
        return

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    ebc = _load_clean64_modules(args.team_clean64_scripts, args.team_v3_scripts)
    ctx = ebc.load_clean64_context()
    dev_chg_set = set(ctx["dev_changed"])
    cat_chg_set = set(ctx["cat_changed"])
    nat_dev = {it["anchor"]["key"]: ebc.parse_native_hetatm_entities(Path(it["row"]["backbone_pdb_path"])) for it in ctx["dev_clean"]}
    nat_cat = {it["anchor"]["key"]: ebc.parse_native_hetatm_entities(Path(it["row"]["backbone_pdb_path"])) for it in ctx["cat_clean"]}

    if args.mode == "wt":
        wt_root = out_root / "wt_preds"
        per_fam = []
        foldable = []
        meta_all = {}
        for panel_tag, items, chg_set, inp_map, nat_map in (
            ("dev", ctx["dev_clean"], dev_chg_set, ctx["dev_v2_inp"], nat_dev),
            ("cat", ctx["cat_clean"], cat_chg_set, ctx["cat_v2_inp"], nat_cat),
        ):
            pdir = wt_root / panel_tag
            todo = {}
            for it in items:
                k = it["anchor"]["key"]
                if find_simplefold2_cif(pdir, k, args.seed) is None:
                    todo[k] = protenix_entry_to_of3_query(inp_map[k])
            meta_all[panel_tag] = run_simplefold2_predict(
                todo, out_root / "wt_work" / panel_tag, pdir,
                sf2_bin=args.sf2_bin, model_dir=args.model_dir, esmc_dir=args.esmc_dir,
                e1_dir=args.e1_dir, cache_dir=args.cache_dir, num_samples=1,
                seed=args.seed, chunk_size=args.chunk_size,
            )
            for it in items:
                k = it["anchor"]["key"]
                rec = ebc.eval_b1_protenix_best_sample(
                    pdir, k, it, nat_map[k], 1, wt_res_heavy=None, expected_entities=ebc.entity_count(inp_map[k])
                )
                if rec is None:
                    continue
                fkey = f"{panel_tag}_{k}"
                if rec["pass_tm08"]:
                    foldable.append(fkey)
                per_fam.append({
                    "key": fkey,
                    "panel": panel_tag,
                    "raw_key": k,
                    "changed_in_v2": k in chg_set,
                    "modality": it["row"]["modality"],
                    "samples": [rec],
                })
        summary = {
            "referee": "simplefold2_850m",
            "panel": "Clean-64 WT",
            "wt_foldable_keys": sorted(foldable),
            "n_wt_foldable": len(foldable),
            "run_meta": meta_all,
            **_summarize_condition(per_fam),
            "per_enzyme": per_fam,
        }
        write_json(out_root / "wt_audit_64.json", summary)
        print(f"[Clean64-SF2 WT] n={summary['n_families']} foldable={len(foldable)} "
              f"catStrict={summary['cat_strict_pct']}% catStrictMA={summary['cat_strict_ma_pct']}% "
              f"lig0={summary['n_missing_ligand_atoms']}", flush=True)
        return

    # mode == "eval"
    if not args.cond or args.seq_dir is None:
        raise ValueError("--mode eval requires --cond and --seq-dir")
    out_json = out_root / "scored_64" / f"{args.cond}.json"
    if out_json.is_file():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        if len(cached.get("per_enzyme", [])) == 64:
            print(f"[Clean64-SF2] Reusing completed {out_json.name}", flush=True)
            return

    meta_all = {}
    for panel_tag, items, inp_map in (
        ("dev", ctx["dev_clean"], ctx["dev_v2_inp"]),
        ("cat", ctx["cat_clean"], ctx["cat_v2_inp"]),
    ):
        seq_file = args.seq_dir / panel_tag / f"{args.cond}.json"
        if not seq_file.is_file():
            raise FileNotFoundError(f"Missing Clean-64 sequence file: {seq_file}")
        seq_map = {
            e["key"]: e["sequences"][: args.fold_k]
            for e in json.loads(seq_file.read_text(encoding="utf-8"))["entries"]
        }
        pdir = out_root / "preds" / panel_tag / args.cond
        todo = {}
        for it in items:
            k = it["anchor"]["key"]
            seqs = seq_map[k]
            if len(seqs) != args.fold_k:
                raise ValueError(f"{args.cond}/{panel_tag}/{k}: expected {args.fold_k} seqs, got {len(seqs)}")
            for si, seq in enumerate(seqs):
                qn = f"{k}__s{si}"
                if find_simplefold2_cif(pdir, qn, args.seed) is None:
                    e = json.loads(json.dumps(inp_map[k]))
                    e["sequences"][0]["proteinChain"]["sequence"] = seq
                    todo[qn] = protenix_entry_to_of3_query(e)
        meta_all[panel_tag] = run_simplefold2_predict(
            todo, out_root / "work" / panel_tag / args.cond, pdir,
            sf2_bin=args.sf2_bin, model_dir=args.model_dir, esmc_dir=args.esmc_dir,
            e1_dir=args.e1_dir, cache_dir=args.cache_dir, num_samples=1,
            seed=args.seed, chunk_size=args.chunk_size,
        )

    wt_dev, wt_cat = _load_sf2_wt_heavy(ebc, ctx, out_root / "wt_preds", args.seed)
    per_fam = []
    for panel_tag, items, chg_set, inp_map, nat_map, wt_map in (
        ("dev", ctx["dev_clean"], dev_chg_set, ctx["dev_v2_inp"], nat_dev, wt_dev),
        ("cat", ctx["cat_clean"], cat_chg_set, ctx["cat_v2_inp"], nat_cat, wt_cat),
    ):
        pdir = out_root / "preds" / panel_tag / args.cond
        for it in items:
            k = it["anchor"]["key"]
            exp_ents = ebc.entity_count(inp_map[k])
            srecs = []
            for si in range(args.fold_k):
                rec = ebc.eval_b1_protenix_best_sample(
                    pdir, f"{k}__s{si}", it, nat_map[k], 1,
                    wt_res_heavy=wt_map.get(k), expected_entities=exp_ents,
                )
                if rec is not None:
                    rec["sample_idx"] = si
                    srecs.append(rec)
            if len(srecs) != args.fold_k:
                raise RuntimeError(f"{args.cond}/{panel_tag}/{k}: scored {len(srecs)}/{args.fold_k}")
            per_fam.append({
                "key": f"{panel_tag}_{k}",
                "panel": panel_tag,
                "raw_key": k,
                "changed_in_v2": k in chg_set,
                "modality": it["row"]["modality"],
                "samples": srecs,
            })

    summary_stats = _summarize_condition(per_fam)
    write_json(out_json, {
        "condition": args.cond,
        "referee": "simplefold2_850m",
        "protocol": {"fold_k": args.fold_k, "num_samples": 1, "seed": args.seed, "msa_mode": "single", "offload_plm": True},
        "run_meta": meta_all,
        **summary_stats,
        "per_enzyme": per_fam,
    })
    print(
        f"[Clean64-SF2 DONE] {args.cond:28s}: catStrict={summary_stats['cat_strict_pct']}% "
        f"(aligned63={summary_stats['cat_strict_aligned63_pct']}%) "
        f"MA={summary_stats['cat_strict_ma_pct']}% clashFree={summary_stats['clash_free_pct']}% "
        f"scTM={summary_stats['mean_scTM']} lig0={summary_stats['n_missing_ligand_atoms']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
