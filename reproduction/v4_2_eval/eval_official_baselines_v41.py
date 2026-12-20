#!/usr/bin/env python3
"""Official LigandMPNN and ProteinMPNN sequence panels on the V4.1 panels (no temperature tuning)."""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
TEAM = Path("/data_raid2/yxhuang/LigandChorus_v3")
sys.path[:0] = [str(TEAM), str(TEAM / "scripts"), str(ROOT)]
from ligandchorus.data import load_record, structure_to_feature_dict
from ligandchorus.evaluation import sequence_recovery_and_diversity
from ligandchorus.rl_rewards import AA_TO_IDX, tokens_to_sequence
from eval_road_b1_inpainting import sample_ar_inpaint, load_official_ar_no_sidechain
from eval_enzbench_dev_3d import load_official_proteinmpnn

OUT = Path("/data_raid2/lyzhao/base_eval_v41_20261219/external_baselines")
G93 = ("/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_panel.jsonl", "/data_raid2/lyzhao/enzyme_dataset_v3plus_20261213/manifests/test_v4_general_93_references.jsonl")
NE = ("/data_raid2/lyzhao/nonenzyme60_v41/nonenzyme60_v41_panel.jsonl", "/data_raid2/lyzhao/nonenzyme60_v41/nonenzyme60_v41_references.jsonl")
CLEAN = ("/data_raid2/lyzhao/base_eval_v41_20261219/external_baselines/clean64_panel.jsonl", "/data_raid2/lyzhao/base_eval_v41_20261219/external_baselines/clean64_refs.jsonl")
WEIGHTS = {
    "official_ar": "/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt",
    "proteinmpnn": "/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/proteinmpnn_v_48_020.pt",
}

def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="official_ar,proteinmpnn"); ap.add_argument("--panels", default="general93,nonenzyme60"); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); dev = torch.device(a.device)
    for mname in a.models.split(","):
        if a.device != "cpu":
            model = load_official_ar_no_sidechain(Path(WEIGHTS[mname]), dev) if mname == "official_ar" else load_official_proteinmpnn(Path(WEIGHTS[mname]), dev)
        else:
            raise RuntimeError("use cuda")
        for panel in a.panels.split(","):
            pp, rp = {"general93": G93, "nonenzyme60": NE, "clean64": CLEAN}[panel]
            pr = rows(pp); rs = {r["key"]: r for r in rows(rp)}
            out = OUT / mname / panel / "sequences"; out.mkdir(parents=True, exist_ok=True); op = out / f"{mname}.json"
            entries = []; t0 = time.monotonic()
            with torch.inference_mode():
                for idx, row in enumerate(pr):
                    k = row["key"]; rec = load_record(Path(row["e18_input_path"]))
                    if row.get("target_chain_label") is not None:
                        ch = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == int(row["target_chain_label"]))
                    else:
                        al = json.loads(Path(row["alignment_path"]).read_text()); cl = int(al.get("target_chain_label", al["input_chain_order"].index(al["target_chain"]))); ch = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
                    ref = rs[k]; nat = np.array([AA_TO_IDX.get(c, 0) for c in ref["native_sequence"]], dtype=np.int64)
                    if len(ch) != len(nat): raise ValueError(f"{k}: chain len {len(ch)} != {len(nat)}")
                    tok = sample_ar_inpaint(model, rec, dev, full_fixed_positions=[], fixed_token_map={}, samples=10, temperature=0.10, seed=20261214 + idx)
                    sub = tok[:, ch].detach().cpu().numpy()
                    m = sequence_recovery_and_diversity(sub, nat, [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat)])
                    entries.append({"key": k, "group": row.get("test_subset") or row.get("family_id") or "all", "family_id": row.get("family_id"), "modality": row.get("modality"), "length": int(len(nat)), **m, "sequences": [tokens_to_sequence(sub[j]) for j in range(sub.shape[0])]})
                    if (idx + 1) % 20 == 0 or idx + 1 == len(pr): print(f"[{mname} {panel}] {idx+1}/{len(pr)} ({time.monotonic()-t0:.1f}s)", flush=True)
            summary = {"n": len(entries), "elapsed_s": round(time.monotonic()-t0,1), "pocket_recovery_mean_pct": round(statistics.mean(e["pocket_recovery"] for e in entries)*100,2), "chain_recovery_mean_pct": round(statistics.mean(e["chain_recovery"] for e in entries)*100,2), "pocket_diversity_mean_pct": round(statistics.mean(e["pocket_diversity"] for e in entries)*100,2), "chain_diversity_mean_pct": round(statistics.mean(e["chain_diversity"] for e in entries)*100,2)}
            if panel == "nonenzyme60":
                fam = {}; [fam.setdefault(e["family_id"], []).append(e) for e in entries]
                summary["n_families"] = len(fam); summary["family_macro_pocket_recovery_mean_pct"] = round(statistics.mean(statistics.mean(e["pocket_recovery"] for e in v) for v in fam.values())*100,2); summary["family_macro_chain_recovery_mean_pct"] = round(statistics.mean(statistics.mean(e["chain_recovery"] for e in v) for v in fam.values())*100,2)
            tmp = op.with_suffix(".json.tmp"); tmp.write_text(json.dumps({"model": mname, "label": f"{mname} (official native decoding T=0.10, unlocked)", "temperature": 0.10, "panel": panel, "summary": summary, "entries": entries}, ensure_ascii=False, indent=2)+"\n"); tmp.replace(op)
            print("[DONE]", mname, panel, summary, flush=True)
        del model; torch.cuda.empty_cache()

if __name__ == "__main__": main()
