#!/usr/bin/env python3
"""Controlled Eval v3.1 Benchmark for V3-Frustra-M5 (Outer-Stable / Inner-Protected) on EnzBench-Dev."""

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

from ligandchorus.data import load_record
from ligandchorus.evaluation import paired_bootstrap_ci, sequence_recovery_and_diversity
from ligandchorus.infer import infer_record
from ligandchorus.models import DecodingPreset, load_checkpoint
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from eval_enzbench_dev_3d import (
    EXTENDED_COORD_AA,
    compute_catalytic_metal_sites,
    eval_protenix_best_sample,
    kabsch_full,
    load_panel_and_refs,
    target_chain_indices,
)
from eval_road_a_v31_audit import (
    compute_clashes,
    match_ligand_entities,
    parse_cif_full,
    parse_native_hetatm_entities,
)

BASELINE_MODELS = ("official_ar", "v3_stage2_8p2", "v3_m5_warm_8p2", "v3_m5_co_8p2")


def _presets(args) -> dict[str, DecodingPreset]:
    return {
        "v3_frustra_m5_warm_8p2": DecodingPreset("v3_frustra_m5_warm_8p2", args.t_in, args.t_out, 8, 2, 0.20, -0.15, True),
        "v3_frustra_m5_co_8p2": DecodingPreset("v3_frustra_m5_co_8p2", args.t_in, args.t_out, 8, 2, 0.20, 0.00, True),
    }


def run_calibrate(args) -> None:
    """Fast independent diversity check on 128 val_v3 enzymes (never touches EnzBench-Dev/Blind)."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    val_rows = [json.loads(ln) for ln in args.val_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = np.linspace(0, len(val_rows) - 1, min(128, len(val_rows)), dtype=int)
    val_128 = [val_rows[i] for i in idx]

    records = []
    for r in val_128:
        rec = load_record(args.val_root / r["npz_relpath"])
        ca = np.asarray(rec["X"], dtype=np.float64)[:, 1, :]
        Y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            Y = Y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        d_lig = np.linalg.norm(ca[:, None, :] - Y[None, :, :], axis=-1).min(axis=-1)
        pkt_idx = [int(i) for i in np.flatnonzero(d_lig <= 8.0)]
        records.append((rec, pkt_idx, np.asarray(rec["S"], dtype=np.int64)))

    def _eval(name: str, model, kind: str, preset: DecodingPreset) -> dict:
        pr, cr, pd, cd = [], [], [], []
        for i, (rec, pkt_idx, nat_tok) in enumerate(records):
            tok_np = infer_record(model, kind, rec, device, preset, samples=6, seed=20261209 + i).clamp(0, 19).cpu().numpy()
            pkt_m = np.zeros(len(nat_tok), dtype=bool)
            pkt_m[pkt_idx] = True
            pr.append(float((tok_np[:, pkt_m] == nat_tok[None, pkt_m]).mean()) * 100.0)
            cr.append(float((tok_np == nat_tok[None, :]).mean()) * 100.0)
            pd.append(float(np.mean([(tok_np[a, pkt_m] != tok_np[b, pkt_m]).mean() for a in range(6) for b in range(a + 1, 6)])) * 100.0)
            cd.append(float(np.mean([(tok_np[a] != tok_np[b]).mean() for a in range(6) for b in range(a + 1, 6)])) * 100.0)
        res = {"name": name, "pkt_rec": round(float(np.mean(pr)), 2), "chain_rec": round(float(np.mean(cr)), 2), "pkt_div": round(float(np.mean(pd)), 2), "chain_div": round(float(np.mean(cd)), 2)}
        print(f"  [val128] {name:30s} | rec={res['pkt_rec']:5.2f}/{res['chain_rec']:5.2f}% | div={res['pkt_div']:5.2f}/{res['chain_div']:5.2f}%", flush=True)
        return res

    out = []
    m5, k5 = load_checkpoint(args.m5_weights, device)
    out.append(_eval("v3_m5_warm_8p2 (0.26/0.32)", m5.eval(), k5, DecodingPreset("m5_w", 0.26, 0.32, 8, 2, 0.20, -0.15, True)))
    del m5

    fm, kf = load_checkpoint(args.ckpt, device)
    fm.eval()
    for tp, tn in ((0.26, 0.32), (0.28, 0.34), (0.28, 0.36)):
        out.append(_eval(f"frustra_warm_8p2 ({tp:.2f}/{tn:.2f})", fm, kf, DecodingPreset(f"fw_{tp}", tp, tn, 8, 2, 0.20, -0.15, True)))
        out.append(_eval(f"frustra_co_8p2   ({tp:.2f}/{tn:.2f})", fm, kf, DecodingPreset(f"fc_{tp}", tp, tn, 8, 2, 0.20, 0.00, True)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "val128_calibration.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def run_seq(args) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows, refs = load_panel_and_refs(args.panel, args.references)
    seq_dir = args.out_dir / "sequences"
    seq_dir.mkdir(parents=True, exist_ok=True)
    model, kind = load_checkpoint(args.ckpt, device)
    model.eval()

    for mname, preset in _presets(args).items():
        t0 = time.monotonic()
        entries = []
        for idx, r in enumerate(rows):
            key = r["key"]
            ref = refs[key]
            rec = load_record(Path(r["e18_input_path"]))
            ch_idx = target_chain_indices(r, rec)
            nat_seq = ref["native_sequence"]
            nat_tok = np.array([AA_TO_IDX[c] for c in nat_seq], dtype=np.int64)
            pkt_idx = [int(p) for p in ref["pocket_positions"]]
            sites = compute_catalytic_metal_sites(rec, ch_idx, nat_tok)

            toks = infer_record(model, kind, rec, device, preset, samples=args.seq_samples, seed=args.seed + idx)
            ch_toks = toks[:, ch_idx].clamp(0, 19).cpu().numpy()
            metrics = sequence_recovery_and_diversity(ch_toks, nat_tok, pkt_idx)

            inner_rec = float((ch_toks[:, sites["inner_45"]] == nat_tok[None, sites["inner_45"]]).mean()) if sites["inner_45"] else None
            metal_exact, metal_ext = None, None
            if sites["metal_hcde"]:
                mi = np.array(sites["metal_hcde"], dtype=np.int64)
                metal_exact = float((ch_toks[:, mi] == nat_tok[None, mi]).mean())
                metal_ext = float(np.isin(ch_toks[:, mi], list(EXTENDED_COORD_AA)).mean())

            entries.append({
                "key": key,
                "group": r["group"],
                "modality": r["modality"],
                "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
                "length": int(len(nat_seq)),
                "n_pocket": len(pkt_idx),
                "pocket_recovery": round(float(metrics["pocket_recovery"]), 5),
                "chain_recovery": round(float(metrics["chain_recovery"]), 5),
                "pocket_diversity": round(float(metrics["pocket_diversity"]), 5),
                "chain_diversity": round(float(metrics["chain_diversity"]), 5),
                "inner_45_recovery": round(inner_rec, 5) if inner_rec is not None else None,
                "metal_hcde_exact_recovery": round(metal_exact, 5) if metal_exact is not None else None,
                "metal_hcde_ext_retention": round(metal_ext, 5) if metal_ext is not None else None,
                "sequences": [tokens_to_sequence(ch_toks[i]) for i in range(len(ch_toks))],
            })

        (seq_dir / f"{mname}.json").write_text(
            json.dumps({"name": mname, "preset": preset.__dict__, "elapsed_s": round(time.monotonic() - t0, 1), "entries": entries}, indent=2) + "\n",
            encoding="utf-8",
        )
        enz = [e for e in entries if e["group"] == "enzyme_dev"]
        post = [e for e in enz if e["is_post_lmpnn"]]
        non = [e for e in entries if e["group"] != "enzyme_dev"]
        mh = [e["metal_hcde_exact_recovery"] for e in enz if e["metal_hcde_exact_recovery"] is not None]
        print(
            f"[Stage A] {mname:24s} | div={np.mean([e['pocket_diversity'] for e in enz])*100:.2f}/{np.mean([e['chain_diversity'] for e in enz])*100:.2f}% "
            f"| enz81={np.mean([e['pocket_recovery'] for e in enz])*100:.2f}/{np.mean([e['chain_recovery'] for e in enz])*100:.2f}% "
            f"| post12={np.mean([e['pocket_recovery'] for e in post])*100:.2f}% | non60={np.mean([e['pocket_recovery'] for e in non])*100:.2f}% "
            f"| metal={np.mean(mh)*100:.2f}% ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


def run_protenix(args) -> None:
    rows, refs = load_panel_and_refs(args.panel, args.references)
    ptx_dir = args.out_dir / "protenix_ism_62"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    wt_sum = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_keys = [x["key"] for x in wt_sum["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80]
    base_inputs = {j["name"]: j for j in json.loads(args.ism_wt_inputs.read_text(encoding="utf-8"))}
    rows_by_key = {r["key"]: r for r in rows if r["group"] == "enzyme_dev"}

    nat_map = {}
    for k in foldable_keys:
        r = rows_by_key[k]
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        nat_y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            nat_y = nat_y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        nat_map[k] = (nat_ca, [int(p) for p in refs[k]["pocket_positions"]], nat_y, r)

    mname = args.model_name
    sdata = json.loads((args.out_dir / "sequences" / f"{mname}.json").read_text(encoding="utf-8"))
    seq_by_key = {e["key"]: e["sequences"][: args.fold_k] for e in sdata["entries"] if e["group"] == "enzyme_dev"}

    model_work = ptx_dir / mname
    pred_out = model_work / "preds"
    pred_out.mkdir(parents=True, exist_ok=True)

    all_jobs, todo_jobs = [], []
    for k in foldable_keys:
        for si, seq in enumerate(seq_by_key[k]):
            jname = f"{k}__s{si}"
            entry = json.loads(json.dumps(base_inputs[k]))
            entry["name"] = jname
            entry["sequences"][0]["proteinChain"]["sequence"] = seq
            all_jobs.append((k, si, jname))
            if not list((pred_out / jname).rglob(f"*_sample_{args.protenix_samples - 1}.cif")):
                todo_jobs.append(entry)

    t0 = time.monotonic()
    if todo_jobs:
        env = os.environ.copy()
        env["PROTENIX_ROOT_DIR"] = str(args.protenix_root)
        env["TORCH_HOME"] = str(args.torch_cache)
        env["LAYERNORM_TYPE"] = "torch"
        env["PATH"] = f"{args.protenix_bin.parent}:{env.get('PATH', '')}"
        chunk_size = 50
        n_chunks = (len(todo_jobs) + chunk_size - 1) // chunk_size
        print(f"[Protenix Eval] {mname}: {len(todo_jobs)}/{len(all_jobs)} complexes in {n_chunks} chunks of {chunk_size} ...", flush=True)
        for ci in range(n_chunks):
            chunk = todo_jobs[ci * chunk_size : (ci + 1) * chunk_size]
            in_json = model_work / f"protenix_inputs_chunk_{ci}.json"
            in_json.write_text(json.dumps(chunk, indent=2), encoding="utf-8")
            proc = subprocess.run(
                [
                    str(args.protenix_bin), "pred", "-i", str(in_json), "-o", str(pred_out),
                    "-n", "protenix_mini_ism_v0.5.0", "-s", "101", "-e", str(args.protenix_samples),
                    "-d", "bf16", "--use_msa", "false", "--use_template", "false",
                    "--trimul_kernel", "torch", "--triatt_kernel", "torch", "--use_default_params", "true",
                ],
                env=env, cwd=str(model_work), check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Protenix failed for {mname} chunk {ci} rc={proc.returncode}")

    by_key = defaultdict(list)
    for k, si, jname in all_jobs:
        nat_ca, pkt_idx, nat_y, _ = nat_map[k]
        rec = eval_protenix_best_sample(pred_out, jname, nat_ca, pkt_idx, nat_y, args.protenix_samples)
        if rec is not None:
            rec["sample_idx"] = si
            by_key[k].append(rec)

    per_enzyme = []
    for k in foldable_keys:
        srecs = by_key.get(k, [])
        if not srecs:
            continue
        r = rows_by_key[k]
        per_enzyme.append({
            "key": k,
            "modality": r["modality"],
            "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)),
            "samples": srecs,
            "mean": {
                "scTM": round(statistics.mean(x["scTM"] for x in srecs), 5),
                "scRMSD": round(statistics.mean(x["scRMSD"] for x in srecs), 4),
                "pkt_global": round(statistics.mean(x["pkt_global"] for x in srecs), 4),
                "pkt_local": round(statistics.mean(x["pkt_local"] for x in srecs), 4),
                "ipTM": round(statistics.mean(x["ipTM"] for x in srecs), 4),
                "ligC": round(statistics.mean(x["ligC"] for x in srecs if x["ligC"] is not None), 4),
                "pass_phys_strict": round(statistics.mean(float(x["pass_phys_strict"]) for x in srecs) * 100.0, 2),
            },
        })
    (ptx_dir / f"{mname}.json").write_text(
        json.dumps({"name": mname, "elapsed_s": round(time.monotonic() - t0, 1), "per_enzyme": per_enzyme}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[Protenix DONE] {mname}: scTM={np.mean([e['mean']['scTM'] for e in per_enzyme]):.4f} "
        f"scRMSD={np.mean([e['mean']['scRMSD'] for e in per_enzyme]):.3f}A "
        f"ipTM={np.mean([e['mean']['ipTM'] for e in per_enzyme]):.4f} "
        f"physStrict={np.mean([e['mean']['pass_phys_strict'] for e in per_enzyme]):.2f}% ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )


def run_audit_v31(args) -> None:
    t0 = time.monotonic()
    rows, refs = load_panel_and_refs(args.panel, args.references)
    rows_by_key = {r["key"]: r for r in rows}
    motifs = json.loads(args.mcsa_manifest.read_text(encoding="utf-8"))
    cat_by_key = {e["key"]: e for e in motifs["entries"] if e["catalytic_positions_0based"]}
    wt = json.loads(args.ism_wt_summary.read_text(encoding="utf-8"))
    foldable_keys = [x["key"] for x in wt["per_enzyme"] if x.get("status") == "ok" and float(x.get("scTM", 0.0)) >= 0.80]

    new_models = list(_presets(args).keys())
    all_models = list(BASELINE_MODELS) + new_models

    def _seq_path(m: str) -> Path:
        p = args.out_dir / "sequences" / f"{m}.json"
        return p if p.is_file() else (args.baseline_dir / "sequences" / f"{m}.json")

    def _ptx_root(m: str) -> Path:
        p = args.out_dir / "protenix_ism_62" / f"{m}.json"
        return (args.out_dir / "protenix_ism_62") if p.is_file() else (args.baseline_dir / "protenix_ism_62")

    seq_maps, stage_a = {}, {}
    for m in all_models:
        sp = _seq_path(m)
        if not sp.is_file():
            continue
        entries = {e["key"]: e for e in json.loads(sp.read_text(encoding="utf-8"))["entries"]}
        seq_maps[m] = entries
        enz = [e for e in entries.values() if e["group"] == "enzyme_dev"]
        post = [e for e in enz if e.get("is_post_lmpnn")]
        non = [e for e in entries.values() if e["group"] != "enzyme_dev"]
        mh = [e["metal_hcde_exact_recovery"] for e in enz if e.get("metal_hcde_exact_recovery") is not None]
        i45 = [e["inner_45_recovery"] for e in enz if e.get("inner_45_recovery") is not None]
        all_cat, nm_cat = [], []
        for k, cinfo in cat_by_key.items():
            if k not in entries:
                continue
            ent = entries[k]
            nat_seq = refs[k]["native_sequence"]
            pos_list = cinfo["catalytic_positions_0based"]
            rate = sum(s[pos] == nat_seq[pos] for s in ent["sequences"] for pos in pos_list) / (len(ent["sequences"]) * len(pos_list))
            ent["_mcsa_all"] = rate
            all_cat.append(rate)
            if ent.get("modality") != "catalytic_metal":
                ent["_mcsa_nm"] = rate
                nm_cat.append(rate)
        stage_a[m] = {
            "div_pkt": round(statistics.mean(e["pocket_diversity"] for e in enz) * 100.0, 2),
            "div_chain": round(statistics.mean(e["chain_diversity"] for e in enz) * 100.0, 2),
            "enz81_pkt": round(statistics.mean(e["pocket_recovery"] for e in enz) * 100.0, 2),
            "enz81_chain": round(statistics.mean(e["chain_recovery"] for e in enz) * 100.0, 2),
            "post12_pkt": round(statistics.mean(e["pocket_recovery"] for e in post) * 100.0, 2),
            "nonenz60_pkt": round(statistics.mean(e["pocket_recovery"] for e in non) * 100.0, 2),
            "inner_45": round(statistics.mean(i45) * 100.0, 2),
            "metal_exact": round(statistics.mean(mh) * 100.0, 2),
            "mcsa_all": round(statistics.mean(all_cat) * 100.0, 2),
            "mcsa_nonmetal": round(statistics.mean(nm_cat) * 100.0, 2),
        }
        s = stage_a[m]
        print(
            f"[Stage A] {m:24s} | div={s['div_pkt']:5.2f}/{s['div_chain']:5.2f} | enz81={s['enz81_pkt']:5.2f}/{s['enz81_chain']:5.2f} "
            f"| post12={s['post12_pkt']:5.2f} | non60={s['nonenz60_pkt']:5.2f} | metal={s['metal_exact']:5.2f} | M-CSA_nm={s['mcsa_nonmetal']:5.2f}%",
            flush=True,
        )

    nat_cache = {}
    for k in foldable_keys:
        r = rows_by_key[k]
        rec = load_record(Path(r["e18_input_path"]))
        ch_idx = target_chain_indices(r, rec)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        pkt_idx = [int(p) for p in refs[k]["pocket_positions"]]
        nat_ents = parse_native_hetatm_entities(Path(r["backbone_pdb_path"]))
        nat_cache[k] = (nat_ca, pkt_idx, nat_ents, r["modality"])

    d3_summary, d3_per_enz = {}, {}
    for m in all_models:
        pr = _ptx_root(m)
        mj = pr / f"{m}.json"
        if not mj.is_file():
            continue
        md = json.loads(mj.read_text(encoding="utf-8"))
        pred_dir = pr / m / "preds"
        enz_recs = []
        for enz_item in md["per_enzyme"]:
            k = enz_item["key"]
            if k not in nat_cache:
                continue
            nat_ca, pkt_idx, nat_ents, modality = nat_cache[k]
            s_metrics = []
            for srec in enz_item["samples"]:
                jname = f"{k}__s{srec['sample_idx']}"
                cifs = sorted((pred_dir / jname).rglob(f"*_sample_{srec['best_sample']}.cif"))
                if not cifs:
                    continue
                ca_p, prot_h, pred_ents = parse_cif_full(cifs[0])
                if len(ca_p) != len(nat_ca) or not pred_ents or not nat_ents:
                    continue
                _, R_pkt, tp_pkt, tq_pkt, _, _ = kabsch_full(ca_p[pkt_idx], nat_ca[pkt_idx]) if len(pkt_idx) >= 4 else kabsch_full(ca_p, nat_ca)
                _, R_glb, tp_glb, tq_glb, _, _ = kabsch_full(ca_p, nat_ca)
                pe_pkt = [{**e, "coords": (e["coords"] - tp_pkt) @ R_pkt.T + tq_pkt, "centroid": ((e["coords"] - tp_pkt) @ R_pkt.T + tq_pkt).mean(0)} for e in pred_ents]
                pe_glb = [{**e, "coords": (e["coords"] - tp_glb) @ R_glb.T + tq_glb, "centroid": ((e["coords"] - tp_glb) @ R_glb.T + tq_glb).mean(0)} for e in pred_ents]
                _, pkt_rmsds = match_ligand_entities(pe_pkt, nat_ents)
                glb_shifts, _ = match_ligand_entities(pe_glb, nat_ents)
                _, noncov_cl = compute_clashes(prot_h, pred_ents, modality, cutoff=2.0)
                lig_rmsd_pkt = float(np.mean(pkt_rmsds)) if pkt_rmsds else float("nan")
                ent_shift_max = float(np.max(glb_shifts)) if glb_shifts else float("nan")
                sc_tm, pkt_g = float(srec["scTM"]), float(srec["pkt_global"])
                s_metrics.append({
                    "scTM": sc_tm,
                    "scRMSD": float(srec["scRMSD"]),
                    "pkt_global": pkt_g,
                    "pkt_local": float(srec["pkt_local"]),
                    "ipTM": float(srec["ipTM"]),
                    "lig_rmsd_pkt": lig_rmsd_pkt,
                    "pass_lig_rmsd2": float(sc_tm >= 0.80 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 2.0) * 100.0,
                    "pass_lig_rmsd3": float(sc_tm >= 0.80 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 3.0) * 100.0,
                    "pass_strict_v31": float(sc_tm >= 0.80 and pkt_g <= 2.0 and np.isfinite(lig_rmsd_pkt) and lig_rmsd_pkt <= 3.0 and noncov_cl == 0) * 100.0,
                    "pass_all_ents_3A": float(sc_tm >= 0.80 and np.isfinite(ent_shift_max) and ent_shift_max <= 3.0) * 100.0,
                    "noncov_clashes": float(noncov_cl),
                    "clash_free_noncov": float(noncov_cl == 0) * 100.0,
                })
            if s_metrics:
                enz_recs.append({"key": k, "modality": modality, "mean": {mk: round(float(np.nanmean([x[mk] for x in s_metrics])), 4) for mk in s_metrics[0]}})

        def _agg(xs: list[dict]) -> dict:
            return {
                "n_enzymes": len(xs),
                "scTM": round(float(np.nanmean([e["mean"]["scTM"] for e in xs])), 4),
                "scRMSD": round(float(np.nanmean([e["mean"]["scRMSD"] for e in xs])), 3),
                "pkt_global": round(float(np.nanmean([e["mean"]["pkt_global"] for e in xs])), 3),
                "pkt_local": round(float(np.nanmean([e["mean"]["pkt_local"] for e in xs])), 3),
                "ipTM": round(float(np.nanmean([e["mean"]["ipTM"] for e in xs])), 4),
                "lig_rmsd_med": round(float(np.nanmedian([e["mean"]["lig_rmsd_pkt"] for e in xs])), 3),
                "lig_rmsd_mean": round(float(np.nanmean([e["mean"]["lig_rmsd_pkt"] for e in xs])), 3),
                "pass_lig_rmsd2": round(float(np.nanmean([e["mean"]["pass_lig_rmsd2"] for e in xs])), 2),
                "pass_lig_rmsd3": round(float(np.nanmean([e["mean"]["pass_lig_rmsd3"] for e in xs])), 2),
                "clash_free": round(float(np.nanmean([e["mean"]["clash_free_noncov"] for e in xs])), 2),
                "mean_clashes": round(float(np.nanmean([e["mean"]["noncov_clashes"] for e in xs])), 3),
                "quad_strict_v31": round(float(np.nanmean([e["mean"]["pass_strict_v31"] for e in xs])), 2),
                "all_ents_3A": round(float(np.nanmean([e["mean"]["pass_all_ents_3A"] for e in xs])), 2),
            }

        ml = [e for e in enz_recs if e["modality"] == "multi_ligand"]
        d3_summary[m] = {"all62": _agg(enz_recs), "multi_ligand_13": _agg(ml)}
        d3_per_enz[m] = {e["key"]: e["mean"] for e in enz_recs}
        a, ml_a = d3_summary[m]["all62"], d3_summary[m]["multi_ligand_13"]
        print(
            f"[3D v3.1] {m:24s} | scTM={a['scTM']:.4f} scRMSD={a['scRMSD']:.3f}A ipTM={a['ipTM']:.4f} "
            f"| ligRMSD={a['lig_rmsd_med']:.2f}/{a['lig_rmsd_mean']:.2f}A (<=2/3:{a['pass_lig_rmsd2']:5.2f}/{a['pass_lig_rmsd3']:5.2f}%) "
            f"| clashF={a['clash_free']:5.2f}%({a['mean_clashes']:.2f}) | QStrict={a['quad_strict_v31']:5.2f}% | mLig={ml_a['all_ents_3A']:5.2f}%",
            flush=True,
        )

    boot = {}
    for ref_m in BASELINE_MODELS:
        boot[f"vs_{ref_m}"] = {}
        for m in new_models:
            if ref_m not in d3_per_enz or m not in d3_per_enz:
                continue
            b_m = {"stage_a": {}, "stage_c": {}}
            rm_a, cm_a = seq_maps[ref_m], seq_maps[m]
            for sname, filt, fn in [
                ("enz81_pkt", lambda e: e["group"] == "enzyme_dev", lambda e: e["pocket_recovery"] * 100.0),
                ("enz81_chain", lambda e: e["group"] == "enzyme_dev", lambda e: e["chain_recovery"] * 100.0),
                ("post12_pkt", lambda e: e["group"] == "enzyme_dev" and e.get("is_post_lmpnn"), lambda e: e["pocket_recovery"] * 100.0),
                ("nonenz60_pkt", lambda e: e["group"] != "enzyme_dev", lambda e: e["pocket_recovery"] * 100.0),
                ("metal_exact", lambda e: e.get("metal_hcde_exact_recovery") is not None, lambda e: e["metal_hcde_exact_recovery"] * 100.0),
                ("mcsa_nonmetal", lambda e: "_mcsa_nm" in e, lambda e: e["_mcsa_nm"] * 100.0),
            ]:
                ks = sorted(k for k in (set(rm_a) & set(cm_a)) if filt(rm_a[k]) and filt(cm_a[k]))
                if ks:
                    b_m["stage_a"][sname] = paired_bootstrap_ci(np.array([fn(cm_a[k]) for k in ks]), np.array([fn(rm_a[k]) for k in ks]), n_boot=10000, seed=20261207)
            rm_c, cm_c = d3_per_enz[ref_m], d3_per_enz[m]
            ks_c = sorted(set(rm_c) & set(cm_c))
            for met in ("scTM", "scRMSD", "ipTM", "lig_rmsd_pkt", "pass_lig_rmsd2", "pass_lig_rmsd3", "clash_free_noncov", "pass_strict_v31"):
                va = np.array([cm_c[k][met] for k in ks_c if np.isfinite(cm_c[k][met]) and np.isfinite(rm_c[k][met])])
                vb = np.array([rm_c[k][met] for k in ks_c if np.isfinite(cm_c[k][met]) and np.isfinite(rm_c[k][met])])
                if len(va) > 0:
                    b_m["stage_c"][met] = paired_bootstrap_ci(va, vb, n_boot=10000, seed=20261207)
            boot[f"vs_{ref_m}"][m] = b_m

    out_p = args.out_dir / "frustra_m5_eval_v31_report.json"
    out_p.write_text(json.dumps({"benchmark": "EnzBench-Dev Eval v3.1 (V3-Frustra-M5 vs Baselines)", "elapsed_s": round(time.monotonic() - t0, 1), "stage_a": stage_a, "stage_c_v31": d3_summary, "bootstrap_10k": boot}, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE Eval v3.1 Audit in {time.monotonic()-t0:.1f}s -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["calibrate", "seq", "protenix", "audit_v31"])
    ap.add_argument("--out-dir", type=Path, default=Path("/data_raid2/lyzhao/v3_frustra_m5_20261209/eval_v31"))
    ap.add_argument("--baseline-dir", type=Path, default=Path("/data_raid2/yxhuang/enzbench_dev_unified_20261207"))
    ap.add_argument("--ckpt", type=Path, default=Path("/data_raid2/lyzhao/v3_frustra_m5_20261209/ckpt/v3_stage2_m5_last.pt"))
    ap.add_argument("--m5-weights", type=Path, default=Path("/data_raid2/lyzhao/v3_m5_posttrain_20261206/v3_stage2_m5_onpolicy/v3_stage2_m5_last.pt"))
    ap.add_argument("--val-manifest", type=Path, default=Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203/manifests/val_v3.jsonl"))
    ap.add_argument("--val-root", type=Path, default=Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203"))
    ap.add_argument("--panel", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_panel.jsonl"))
    ap.add_argument("--references", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_v3/enzbench_dev_v3_references.jsonl"))
    ap.add_argument("--ism-wt-summary", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_mini_ism_v0.5.0_summary.json"))
    ap.add_argument("--ism-wt-inputs", type=Path, default=Path("/data_raid2/lyzhao/enzbench_dev_boltz2_wt_audit_20261207/protenix_mini_ism_81/protenix_inputs.json"))
    ap.add_argument("--mcsa-manifest", type=Path, default=Path("/data_raid2/lyzhao/road_a_v31_fix/enzbench_dev_catalytic_motifs.json"))
    ap.add_argument("--protenix-bin", type=Path, default=Path("/data_raid2/lyzhao/envs/protenix/bin/protenix"))
    ap.add_argument("--protenix-root", type=Path, default=Path("/data_raid2/lyzhao/cache/protenix"))
    ap.add_argument("--torch-cache", type=Path, default=Path("/data_raid2/lyzhao/cache/torch"))
    ap.add_argument("--model-name", default="v3_frustra_m5_warm_8p2")
    ap.add_argument("--t-in", type=float, default=0.26)
    ap.add_argument("--t-out", type=float, default=0.32)
    ap.add_argument("--seq-samples", type=int, default=10)
    ap.add_argument("--fold-k", type=int, default=2)
    ap.add_argument("--protenix-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    if args.stage == "calibrate":
        run_calibrate(args)
    elif args.stage == "seq":
        run_seq(args)
    elif args.stage == "protenix":
        run_protenix(args)
    elif args.stage == "audit_v31":
        run_audit_v31(args)


if __name__ == "__main__":
    main()
