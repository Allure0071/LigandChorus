#!/usr/bin/env python3
"""Clean-64 Eval v3.2 for external baselines (native unlocked sequences, no temperature tuning)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
THIS = Path(__file__).resolve().parent
TEAM = Path("/data_raid2/yxhuang/p1_causal_and_rebalance_20261214/scripts")
sys.path[:0] = [str(TEAM), str(THIS)]
import eval_batch_clean64 as ebc
from eval_base_clean64 import run_protenix_direct

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default="official_ar,proteinmpnn,lasermpnn,adflip"); ap.add_argument("--stage", default="all", choices=["prep", "fold", "score", "all"]); a = ap.parse_args()
    root = Path("/data_raid2/lyzhao/base_eval_v41_20261219")
    ext = root / "external_baselines"
    out = root / "external_clean64"; out.mkdir(parents=True, exist_ok=True)
    names = [x.strip() for x in a.models.split(",") if x.strip()]
    ebc.run_protenix_chunk = run_protenix_direct
    ctx = ebc.load_clean64_context()
    print(f"[EXTCLEAN64] dev={len(ctx['dev_clean'])} cat={len(ctx['cat_clean'])}", flush=True)
    allkeys = {it["anchor"]["key"] for it in ctx["dev_clean"] + ctx["cat_clean"]}
    for name in names:
        raw_path = ext / name / "clean64" / "sequences" / f"{name}.json"
        raw = json.loads(raw_path.read_text())
        smap = {e["key"]: e["sequences"] for e in raw["entries"]}
        missing = sorted(allkeys - set(smap))
        if missing: raise KeyError(f"{name}: missing sequences for {missing}")
        for tag, items in (("dev", ctx["dev_clean"]), ("cat", ctx["cat_clean"])):
            d = out / "sequences" / tag; d.mkdir(parents=True, exist_ok=True)
            entries = [{"key": it["anchor"]["key"], "sequences": smap[it["anchor"]["key"]][:10]} for it in items]
            (d / f"{name}__unlocked.json").write_text(json.dumps({"condition": f"{name}__unlocked", "entries": entries}) + "\n")
    specs = [{"name": n, "modes": ["unlocked"], "external": True} for n in names]
    (out / "specs.json").write_text(json.dumps(specs, indent=2) + "\n")
    if a.stage in ("fold", "all"): ebc.stage_fold(specs, ctx, out, 4, 5, 64)
    if a.stage in ("score", "all"): ebc.stage_score(specs, ctx, out, 4, 5)
    print("[EXTCLEAN64] STAGE COMPLETE", flush=True)
if __name__ == "__main__": main()
