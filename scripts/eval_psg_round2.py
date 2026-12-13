#!/usr/bin/env python3
"""Focused Round-2 clean-scale Pocket-Remask-Protected Spatial-Gibbs screen (v6, v7, v8).

Zero-leakage val_v3 calibration + EnzBench-Dev 141 + 25-enz 4-Judge Evo+Stability.
Saves sequences directly into `/data_raid2/yxhuang/pocket_protected_sg_20261213/road_a_sequences/`
so `--stage fold_road_a` and `--stage summarize` in `eval_pocket_protected_sg.py` work seamlessly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

os.environ["HF_HUB_OFFLINE"] = "1"

REPO_ROOT = Path("/data_raid2/yxhuang/LigandChorus_v3")
for _p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "scripts"),
    "/data_raid2/yxhuang/v3_two_stage_20261204",
    "/data_raid2/lyzhao/v23_evorl_nextgen_20261205",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pocket_protected_sg import (
    DEV_MCSA,
    DEV_PANEL,
    DEV_REFS,
    EVO_CACHE_25,
    EVO_PANEL_25,
    OUT_ROOT,
    V3_M5_CKPT,
    V3_ROOT,
    VAL_V3_RESOLVED,
    sample_v3_pocket_protected,
)
from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.models import load_checkpoint
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from train_v23_evorl_online_modeb import OnlineModeBScorer

ROUND2_SPECS = {
    "v6_maxp_scfnms_prot": dict(
        rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
        conf_mode="max_p", schedule="ramp15", spatial_r_cut=7.0, spatial_scope="scaffold_only",
        remask_mode="early_first", remask_no_repeat=True, remask_spatial=True,
        pocket_remask_bias=-0.25,
    ),
    "v7_margin_scfnms_prot": dict(
        rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
        conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0, spatial_scope="scaffold_only",
        remask_mode="early_first", remask_no_repeat=True, remask_spatial=True,
        pocket_remask_bias=-0.25,
    ),
    "v8_sg_protrem_only": dict(
        rounds=8, refine_rounds=2, remask_frac=0.20, shell_bonus=-0.15,
        conf_mode="margin", schedule="ramp15", spatial_r_cut=7.0, spatial_scope="all",
        remask_mode="early_first", remask_no_repeat=True, remask_spatial=True,
        pocket_remask_bias=-0.25,
    ),
}


def main():
    device = torch.device("cuda:0")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    seq_a_dir = OUT_ROOT / "road_a_sequences"
    seq_a_dir.mkdir(parents=True, exist_ok=True)

    model, kind = load_checkpoint(V3_M5_CKPT, device)
    assert kind == "v3_stage2"

    # Load exact base_warm_8p2 val_v3 target already computed
    base_v3 = {"pkt_rec": 61.33, "nov_pkt_rec": 58.11, "chn_rec": 57.91, "pkt_div": 15.51, "chn_div": 20.50}
    print("=== [Round 2A] val_v3 Calibration (v6, v7, v8) ===", flush=True)
    val_rows = [json.loads(ln) for ln in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_pre = []
    for r in val_rows:
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        with torch.inference_mode():
            enc = model.encode(feat)
        native = feat["S"]
        tcl = r["target_chain_labels"]
        sm = (
            feat["mask"].bool()
            & torch.isin(feat["chain_labels"], torch.tensor(tcl, device=device, dtype=torch.long))
            & (native >= 0)
            & (native < 20)
        )
        ch_idx = torch.nonzero(sm[0], as_tuple=False).flatten().cpu().numpy()
        nat_sub = native[0, ch_idx].cpu().numpy()
        g2l = {int(g): li for li, g in enumerate(ch_idx.tolist())}
        pkt_local = [g2l[int(p)] for p in r["pocket_positions_global"] if int(p) in g2l]
        val_pre.append({
            "subset": r["val_subset"],
            "enc": tuple(t.detach() if torch.is_tensor(t) else t for t in enc),
            "X": feat["X"], "mask": feat["mask"], "design": feat["mask"].bool() & feat["chain_mask"].bool(),
            "ch_idx": ch_idx, "nat_sub": nat_sub, "pkt_local": pkt_local,
        })

    def eval_v3(cfg: dict) -> dict:
        pr, cr, pd, cd, nov_pr = [], [], [], [], []
        for i, v in enumerate(val_pre):
            tok = sample_v3_pocket_protected(model, v["enc"], v["X"], v["mask"], v["design"], samples=10, seed=1000 + i, **cfg)
            sub = tok[:, v["ch_idx"]].detach().cpu().numpy()
            m = sequence_recovery_and_diversity(sub, v["nat_sub"], v["pkt_local"])
            pr.append(m["pocket_recovery"]); cr.append(m["chain_recovery"])
            pd.append(m["pocket_diversity"]); cd.append(m["chain_diversity"])
            if v["subset"] == "val_v3_novel_fam":
                nov_pr.append(m["pocket_recovery"])
        return {
            "pkt_rec": round(statistics.mean(pr) * 100, 2),
            "nov_pkt_rec": round(statistics.mean(nov_pr) * 100, 2),
            "chn_rec": round(statistics.mean(cr) * 100, 2),
            "pkt_div": round(statistics.mean(pd) * 100, 2),
            "chn_div": round(statistics.mean(cd) * 100, 2),
        }

    cal_selected, cal_grids = {}, {}
    for vname, spec in ROUND2_SPECS.items():
        grid, chosen, best_sc = [], None, 1e9
        for t_in, t_out in ((0.25, 0.36), (0.25, 0.37), (0.26, 0.37)):
            c = {"inside": t_in, "outside": t_out, **spec}
            res = eval_v3(c)
            grid.append({"inside": t_in, "outside": t_out, **res})
            print(f"    [grid] {vname:22s} ({t_in:.2f}/{t_out:.2f}): div={res['pkt_div']:.2f}/{res['chn_div']:.2f}% pkt={res['pkt_rec']:.2f}%", flush=True)
            dp, dc = res["pkt_div"] - base_v3["pkt_div"], res["chn_div"] - base_v3["chn_div"]
            if dp >= -0.35 and dc >= -0.35:
                sc = abs(dp) * 1.2 + abs(dc)
                if sc < best_sc:
                    best_sc, chosen = sc, (c, res)
        if chosen is None:
            br = min(grid, key=lambda x: abs(x["pkt_div"] - base_v3["pkt_div"]) * 1.2 + abs(x["chn_div"] - base_v3["chn_div"]))
            chosen = ({"inside": br["inside"], "outside": br["outside"], **spec}, br)
        cal_grids[vname] = grid
        cal_selected[vname] = chosen[0]
        print(
            f"  [val_v3 SEL] {vname:22s} | T={chosen[0]['inside']:.2f}/{chosen[0]['outside']:.2f} | "
            f"pkt={chosen[1]['pkt_rec']:.2f}% (nov={chosen[1]['nov_pkt_rec']:.2f}%) | chn={chosen[1]['chn_rec']:.2f}% | "
            f"div={chosen[1]['pkt_div']:.2f}/{chosen[1]['chn_div']:.2f}%",
            flush=True,
        )

    val_pre.clear()
    torch.cuda.empty_cache()

    print("\n=== [Round 2B] EnzBench-Dev Stage A (141) ===", flush=True)
    rows = [json.loads(ln) for ln in DEV_PANEL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["key"]: r for r in (json.loads(ln) for ln in DEV_REFS.read_text(encoding="utf-8").splitlines() if ln.strip())}
    mcsa_data = json.loads(DEV_MCSA.read_text(encoding="utf-8"))
    mcsa_nm_map = {e["key"]: [int(p) for p in e["catalytic_positions_0based"]]
                   for e in mcsa_data.get("entries", []) if e.get("modality") != "catalytic_metal" and e.get("catalytic_positions_0based")}
    metal_cat_map = {e["key"]: [int(p) for p in e["catalytic_positions_0based"]]
                     for e in mcsa_data.get("entries", []) if e.get("modality") == "catalytic_metal" and e.get("catalytic_positions_0based")}

    dev_pre = []
    for idx, r in enumerate(rows):
        rec = load_record(Path(r["e18_input_path"]))
        mp = json.loads(Path(r["alignment_path"]).read_text(encoding="utf-8"))
        cl = mp["input_chain_order"].index(mp["target_chain"])
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        ref = refs[r["key"]]
        nat_tok = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
        pkt_pos = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_tok)]
        feat = structure_to_feature_dict(rec, device, include_ctx48=True)
        with torch.inference_mode():
            enc = model.encode(feat)
        dev_pre.append({
            "idx": idx, "row": r, "ch_idx": ch_idx, "nat_tok": nat_tok, "pkt_pos": pkt_pos,
            "enc": tuple(t.detach() if torch.is_tensor(t) else t for t in enc),
            "X": feat["X"], "mask": feat["mask"], "design": feat["mask"].bool() & feat["chain_mask"].bool(),
        })

    stage_a_summary, seqs_a_map = {}, {}
    for vname, cfg in cal_selected.items():
        torch.cuda.synchronize()
        t0 = time.monotonic()
        entries_out, v_seqs = [], {}
        enz_pkt, enz_chn, enz_pdiv, enz_cdiv, post_pkt, nonenz_pkt, mcsa_nm, metal_c, mlig_pkt = [], [], [], [], [], [], [], [], []
        for item in dev_pre:
            r = item["row"]
            tok_full = sample_v3_pocket_protected(
                model, item["enc"], item["X"], item["mask"], item["design"],
                samples=10, seed=20261207 + item["idx"], **cfg,
            )
            tok_sub = tok_full[:, item["ch_idx"]].detach().cpu().numpy()
            nat_tok = item["nat_tok"]
            m = sequence_recovery_and_diversity(tok_sub, nat_tok, item["pkt_pos"])
            seqs = [tokens_to_sequence(tok_sub[k]) for k in range(tok_sub.shape[0])]
            entries_out.append({
                "key": r["key"], "group": r["group"], "modality": r.get("modality", ""),
                "is_post_lmpnn": bool(r.get("is_post_lmpnn", False)), **m, "sequences": seqs,
            })
            if r["group"] == "enzyme_dev":
                enz_pkt.append(m["pocket_recovery"]); enz_chn.append(m["chain_recovery"])
                enz_pdiv.append(m["pocket_diversity"]); enz_cdiv.append(m["chain_diversity"])
                if r.get("is_post_lmpnn"):
                    post_pkt.append(m["pocket_recovery"])
                if r.get("modality") == "multi_ligand":
                    mlig_pkt.append(m["pocket_recovery"])
                if r["key"] in mcsa_nm_map:
                    cpos = [p for p in mcsa_nm_map[r["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        mcsa_nm.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                if r["key"] in metal_cat_map:
                    cpos = [p for p in metal_cat_map[r["key"]] if 0 <= p < len(nat_tok)]
                    if cpos:
                        metal_c.append(float((tok_sub[:, cpos] == nat_tok[None, cpos]).mean()))
                v_seqs[r["key"]] = seqs
            else:
                nonenz_pkt.append(m["pocket_recovery"])
        torch.cuda.synchronize()
        elapsed = round(time.monotonic() - t0, 1)
        st = {
            "T": f"{cfg['inside']:.2f}/{cfg['outside']:.2f}", "sample_s": elapsed,
            "pkt_div": round(statistics.mean(enz_pdiv) * 100, 2), "chn_div": round(statistics.mean(enz_cdiv) * 100, 2),
            "enz81_pkt": round(statistics.mean(enz_pkt) * 100, 2), "enz81_chn": round(statistics.mean(enz_chn) * 100, 2),
            "post12_pkt": round(statistics.mean(post_pkt) * 100, 2), "nonenz60_pkt": round(statistics.mean(nonenz_pkt) * 100, 2),
            "mlig_pkt": round(statistics.mean(mlig_pkt) * 100, 2), "mcsa_nm21": round(statistics.mean(mcsa_nm) * 100, 2),
            "metal_cat": round(statistics.mean(metal_c) * 100, 2) if metal_c else 0.0,
        }
        stage_a_summary[vname] = st
        seqs_a_map[vname] = v_seqs
        (seq_a_dir / f"{vname}.json").write_text(json.dumps({"summary": st, "entries": entries_out}, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [RoadA-Seq] {vname:22s} | T={st['T']} t={elapsed:4.1f}s | div={st['pkt_div']:5.2f}/{st['chn_div']:5.2f}% | "
            f"enz81={st['enz81_pkt']:5.2f}/{st['enz81_chn']:5.2f}% | post12={st['post12_pkt']:5.2f}% | "
            f"mlig={st['mlig_pkt']:5.2f}% | mcsaNM={st['mcsa_nm21']:5.2f}% | metal={st['metal_cat']:5.2f}%",
            flush=True,
        )

    dev_pre.clear()
    del model
    torch.cuda.empty_cache()

    print("\n=== [Round 2C] 4-Judge Evo+Stability (25 Enzymes) ===", flush=True)
    panel_25 = [json.loads(ln) for ln in EVO_PANEL_25.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scorer = OnlineModeBScorer(device)
    evo_summary = {}
    for vname in cal_selected:
        vg_l, pr_l, e3_l, th_tot_l, th_pkt_l, th_scf_l = [], [], [], [], [], []
        for idx_e, it in enumerate(panel_25):
            k = it["key"]
            wt_np = np.array([AA_TO_IDX[ch] for ch in it["sequence"]], dtype=np.int64)
            L = len(wt_np)
            pkt_bool = np.zeros(L, dtype=bool)
            for p in it["pkt_0"]:
                if 0 <= p < L:
                    pkt_bool[p] = True
            pos_arange = np.arange(L)
            pos_w = np.where(pkt_bool, 2.0, 1.0); pos_w = pos_w / pos_w.sum()
            with np.load(EVO_CACHE_25 / f"{k}.npz") as z:
                vg_tab, th_tab = z["vespag_v2"].astype(np.float32), z["thermompnn25"].astype(np.float32)
                prosst_ss, esm3_st = z["prosst_ss"], z["esm3_st"]
            arr = np.array([[AA_TO_IDX[ch] for ch in s] for s in seqs_a_map[vname][k][:4]], dtype=np.int64)
            pr_m, e3_m = scorer.score_group_online(
                torch.from_numpy(arr).long().to(device), prosst_ss, esm3_st, pkt_bool, np.random.default_rng(20261207 + idx_e)
            )
            vg_v, th_t, th_p, th_s = [], [], [], []
            for row in arr:
                vg_v.append(float((vg_tab[pos_arange, row] * pos_w).sum()))
                mut = row != wt_np
                ma, mp, ms = np.where(mut)[0], np.where(mut & pkt_bool)[0], np.where(mut & ~pkt_bool)[0]
                th_t.append(float(th_tab[ma, row[ma]].sum()) if len(ma) else 0.0)
                th_p.append(float(th_tab[mp, row[mp]].sum()) if len(mp) else 0.0)
                th_s.append(float(th_tab[ms, row[ms]].sum()) if len(ms) else 0.0)
            vg_l.append(statistics.mean(vg_v)); pr_l.append(float(pr_m.mean())); e3_l.append(float(e3_m.mean()))
            th_tot_l.append(statistics.mean(th_t)); th_pkt_l.append(statistics.mean(th_p)); th_scf_l.append(statistics.mean(th_s))
        er = {
            "vespag_w": round(statistics.mean(vg_l), 4), "prosst_3d": round(statistics.mean(pr_l), 4),
            "esm3_3d": round(statistics.mean(e3_l), 4), "thermo_total": round(statistics.mean(th_tot_l), 2),
            "thermo_pocket": round(statistics.mean(th_pkt_l), 2), "thermo_scaffold": round(statistics.mean(th_scf_l), 2),
        }
        evo_summary[vname] = er
        sa = stage_a_summary[vname]
        print(
            f"  [Evo4] {vname:22s} | div={sa['pkt_div']:5.2f}/{sa['chn_div']:5.2f}% | mcsa={sa['mcsa_nm21']:5.2f}% | "
            f"VG={er['vespag_w']:+.4f} | ProSST={er['prosst_3d']:+.4f} | ESM3={er['esm3_3d']:+.4f} | "
            f"ThTot={er['thermo_total']:+6.2f} (pkt={er['thermo_pocket']:+5.2f}, scf={er['thermo_scaffold']:+6.2f})",
            flush=True,
        )

    out_p = OUT_ROOT / "round2_screen_summary.json"
    out_p.write_text(
        json.dumps({"selected": cal_selected, "grids": cal_grids, "stage_a_141": stage_a_summary, "evo4_25": evo_summary}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n=== ROUND 2 COMPLETE -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
