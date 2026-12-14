#!/usr/bin/env python3
"""Phase 2A-2 (GPU 0): Run True-Holo Protenix-Mini-ISM v0.5.0 (-e 5) WT foldability audit on EnzBench-CatInpaint.

Uses the exact same Protenix-Mini-ISM v0.5.0 (-e 5, bf16, zero MSA/template) protocol and scTM >= 0.80
WT foldability gate as EnzBench-Dev, producing `protenix_mini_ism_v0.5.0_summary.json` directly
compatible with `eval_road_b1_inpainting.py` and `eval_road_b1_attribution.py`.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .ligand_inventory import check_cached_inputs
else:
    from ligand_inventory import check_cached_inputs

REPO_ROOT = Path("/data_raid2/yxhuang/LigandChorus_v3")
for _p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_enzbench_dev_3d import kabsch_full, target_chain_indices
from eval_road_a_v31_audit import match_ligand_entities, parse_native_hetatm_entities
from eval_road_b1_inpainting import parse_cif_backbone_and_heavy
from ligandchorus.data import load_record
from ligandchorus.evaluation import kabsch_rmsd_and_tm

OUT_ROOT = Path(os.environ.get("LC_CAT_PANEL", "/data_raid2/yxhuang/enzbench_catinpaint_v1"))
WT_DIR = Path(os.environ.get("LC_CAT_WT_OUTPUT", OUT_ROOT / "protenix_wt_audit"))
PROTENIX_BIN = Path("/data_raid2/lyzhao/envs/protenix/bin/protenix")
PROTENIX_ROOT = Path("/data_raid2/lyzhao/cache/protenix")
TORCH_CACHE = Path("/data_raid2/lyzhao/cache/torch")


def score_wt_case(pred_dir: Path, row: dict, ref: dict, n_samples: int = 5) -> dict:
    key = row["key"]
    rec = load_record(Path(row["e18_input_path"]))
    mapping = json.loads(Path(row["alignment_path"]).read_text(encoding="utf-8"))
    cl_id = mapping["input_chain_order"].index(mapping["target_chain"])
    t_idx = np.where(rec["chain_labels"] == cl_id)[0]
    nat_bb = rec["X"][t_idx].astype(np.float64)
    nat_ca = nat_bb[:, 1, :]
    pkt_pos = np.asarray(ref["pocket_positions"], dtype=np.int64)
    nat_ents = parse_native_hetatm_entities(Path(row["backbone_pdb_path"]))

    best = None
    best_rank = -1e9
    for si in range(n_samples):
        cifs = sorted((pred_dir / key).rglob(f"*_sample_{si}.cif"))
        if not cifs:
            continue
        cif_p = cifs[0]
        conf_p = cif_p.parent / cif_p.name.replace(".cif", ".json").replace("sample_", "summary_confidence_sample_")
        if not conf_p.is_file():
            # fallback search
            confs = sorted(cif_p.parent.glob(f"*summary_confidence*sample_{si}.json"))
            conf_p = confs[0] if confs else None
        iptm = ptm = rank = 0.0
        if conf_p and conf_p.is_file():
            cj = json.loads(conf_p.read_text(encoding="utf-8"))
            iptm = float(cj.get("iptm", cj.get("chain_pair_iptm", 0.0)) or 0.0)
            ptm = float(cj.get("ptm", 0.0) or 0.0)
            rank = float(cj.get("ranking_score", 0.8 * iptm + 0.2 * ptm) or 0.0)

        pred_bb, _, _, pred_ligs = parse_cif_backbone_and_heavy(cif_p)
        if len(pred_bb) != len(nat_bb):
            continue
        pred_ca = pred_bb[:, 1, :]
        pred_ca_al, R_glb, t_p, t_q, sc_rmsd, sc_tm = kabsch_full(pred_ca, nat_ca)
        pkt_g = float(np.sqrt(np.mean(np.sum((pred_ca_al[pkt_pos] - nat_ca[pkt_pos]) ** 2, axis=-1))))
        pkt_l = kabsch_rmsd_and_tm(pred_ca[pkt_pos], nat_ca[pkt_pos])[0] if len(pkt_pos) >= 3 else pkt_g

        lig_c = None
        nat_y = rec["Y"].astype(np.float64)
        lig_p = np.concatenate([e["coords"] for e in pred_ligs], axis=0) if pred_ligs else np.zeros((0, 3))
        if len(lig_p) > 0 and len(nat_y) > 0:
            lig_al = (lig_p - t_p) @ R_glb.T + t_q
            lig_c = float(np.linalg.norm(lig_al.mean(0) - nat_y.mean(0)))

        if rank > best_rank:
            best_rank = rank
            best = {
                "key": key,
                "status": "ok",
                "modality": row["modality"],
                "ec1": row["ec1"],
                "length": len(nat_bb),
                "lig_sig": row["lig_sig"],
                "scTM": round(float(sc_tm), 4),
                "scRMSD": round(float(sc_rmsd), 3),
                "pkt_global_RMSD": round(float(pkt_g), 3),
                "pkt_local_RMSD": round(float(pkt_l), 3),
                "lig_centroid_err": round(float(lig_c), 3) if lig_c is not None else None,
                "iptm": round(float(iptm), 4),
                "ptm": round(float(ptm), 4),
                "ranking_score": round(float(rank), 4),
                "best_sample": si,
            }
    if best is None:
        return {"key": key, "status": "fail_no_valid_cif", "modality": row["modality"], "ec1": row["ec1"], "length": len(nat_bb)}
    return best


def main():
    t0 = time.monotonic()
    WT_DIR.mkdir(parents=True, exist_ok=True)
    pred_out = WT_DIR / "preds"
    pred_out.mkdir(parents=True, exist_ok=True)

    panel = {r["key"]: r for r in (json.loads(l) for l in (OUT_ROOT / "enzbench_catinpaint_panel.jsonl").open() if l.strip())}
    refs = {r["key"]: r for r in (json.loads(l) for l in (OUT_ROOT / "enzbench_catinpaint_references.jsonl").open() if l.strip())}
    anchors = json.loads((OUT_ROOT / "enzbench_catinpaint_anchors_manifest.json").read_text(encoding="utf-8"))
    anchor_by_key = {e["key"]: e for e in anchors["entries"]}
    wt_inputs = json.loads((OUT_ROOT / "protenix_wt_inputs.json").read_text(encoding="utf-8"))
    check_cached_inputs(WT_DIR / "protenix_inputs.json", wt_inputs)
    check_cached_inputs(WT_DIR / "protenix_inputs_todo.json", wt_inputs)

    # Resume-friendly: only run missing jobs
    todo = [j for j in wt_inputs if not list((pred_out / j["name"]).rglob("*_sample_4.cif"))]
    print(f"=== Protenix-Mini-ISM v0.5.0 (-e 5) WT Audit on EnzBench-CatInpaint: {len(todo)}/{len(wt_inputs)} todo ===", flush=True)

    if todo:
        todo_json = WT_DIR / "protenix_inputs_todo.json"
        todo_json.write_text(json.dumps(todo, indent=2), encoding="utf-8")
        env = os.environ.copy()
        env["PROTENIX_ROOT_DIR"] = str(PROTENIX_ROOT)
        env["TORCH_HOME"] = str(TORCH_CACHE)
        env["LAYERNORM_TYPE"] = "torch"
        env["PATH"] = f"{PROTENIX_BIN.parent}:{env.get('PATH', '')}"
        cmd = [
            str(PROTENIX_BIN),
            "pred",
            "-i", str(todo_json),
            "-o", str(pred_out),
            "-n", "protenix_mini_ism_v0.5.0",
            "-s", "101",
            "-e", "5",
            "-d", "bf16",
            "--use_msa", "false",
            "--use_template", "false",
            "--trimul_kernel", "torch",
            "--triatt_kernel", "torch",
            "--use_default_params", "true",
        ]
        proc = subprocess.run(cmd, env=env, cwd=str(WT_DIR), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Protenix WT audit failed with rc={proc.returncode}")

    per_enz = []
    for j in wt_inputs:
        k = j["name"]
        res = score_wt_case(pred_out, panel[k], refs[k], n_samples=5)
        res["anchor_type"] = anchor_by_key[k]["anchor_type"]
        res["anchor_sources"] = anchor_by_key[k]["anchor_sources"]
        per_enz.append(res)

    ok_enz = [x for x in per_enz if x["status"] == "ok"]
    foldable = [x for x in ok_enz if x["scTM"] >= 0.80]
    summary = {
        "mode": "protenix_mini_ism_v0.5.0",
        "benchmark": "EnzBench-CatInpaint-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "n_total": len(wt_inputs),
        "n_ok": len(ok_enz),
        "n_tm_ge_080": len(foldable),
        "wt_foldable_pct": round(len(foldable) * 100.0 / max(len(wt_inputs), 1), 2),
        "mean_scTM_all": round(statistics.mean(x["scTM"] for x in ok_enz), 4) if ok_enz else 0.0,
        "median_scTM_all": round(statistics.median(x["scTM"] for x in ok_enz), 4) if ok_enz else 0.0,
        "foldable_by_anchor_type": dict(Counter(x["anchor_type"] for x in foldable)),
        "foldable_by_modality": dict(Counter(x["modality"] for x in foldable)),
        "foldable_by_ec1": dict(sorted(Counter(x["ec1"] for x in foldable).items())),
        "per_enzyme": per_enz,
    }
    sum_path = WT_DIR / "protenix_mini_ism_v0.5.0_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Also copy protenix_wt_inputs.json inside WT_DIR as protenix_inputs.json for 1:1 path convention
    (WT_DIR / "protenix_inputs.json").write_text((OUT_ROOT / "protenix_wt_inputs.json").read_text(encoding="utf-8"), encoding="utf-8")

    print("\n=== EnzBench-CatInpaint Protenix WT Audit COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_enzyme"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
