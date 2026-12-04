#!/usr/bin/env python3
"""Fair Same-Card RTX 5090 Latency Benchmark (test140) + Full val_v3 5-Modality Breakdown.

Compares on the EXACT SAME RTX 5090 GPU (samples=10, torch.cuda.synchronize()):
  1. Official LigandMPNN (AR, T=0.1, ligandmpnn_v_32_010_25.pt)
  2. E18 architecture (steps=20, T_in=0.12 / T_out=0.29, Nov-27 best.pt on 10666)
  3. LigandChorus V2.2-125k (3+1, T_in=0.27 / T_out=0.41, v2_last.pt)
  4. LigandChorus V2.3-200k (3+1, T_in=0.28 / T_out=0.43, v2_step200000.pt)

Outputs: /data_raid2/yxhuang/v23_eval_and_posttrain_20261204/fair_5090_and_valv3_report.json
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

import numpy as np
import torch

REPO = Path("/data_raid2/lyzhao/projects/LigandChorus")
PEER = REPO / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import metrics as val_metrics
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.model import build_model as build_e18_model
from ligandchorus.sampling import sample as sample_e18
from reproduction.v2_enzyme.eval import build_from_protocol

DEVICE = torch.device("cuda:0")
OUT_DIR = Path("/data_raid2/yxhuang/v23_eval_and_posttrain_20261204")
OUT_DIR.mkdir(parents=True, exist_ok=True)

AR_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_weights/ligandmpnn_v_32_010_25.pt")
E18_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/val_batches/ligandchorus_enzyme_validation_20261127.GvlUGC/best.pt")
V22_WEIGHTS = Path("/data_raid2/yxhuang/data_mirror/v2_2_formal125k/v2_last.pt")
V23_WEIGHTS = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/v2_step200000.pt")
V23_PROTO = Path("/data_raid2/lyzhao/ligandchorus_v2_3_formal200k/protocol.json")

F140_DIR = Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140")
VAL_V3_RESOLVED = Path("/data_raid2/lyzhao/v23_mmap_datasets/val_v3_resolved.jsonl")
V3_ROOT = Path("/data_raid2/lyzhao/enzyme_dataset_v3_20261203")

SEED_BASE = 0
SAMPLES = 10


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models():
    proto = json.loads(V23_PROTO.read_text(encoding="utf-8"))
    # 1. Official AR LigandMPNN
    ar_model = build_e18_model(DEVICE).ligandmpnn.eval()
    ar_ckpt = torch.load(AR_WEIGHTS, map_location="cpu", weights_only=True)
    ar_model.load_state_dict(ar_ckpt["model_state_dict"])
    ar_model.eval()

    # 2. E18
    e18_model = None
    e18_status = "ok"
    try:
        m = build_e18_model(DEVICE).eval()
        sd = torch.load(E18_WEIGHTS, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        m.load_state_dict(sd)
        e18_model = m.eval()
    except Exception as exc:
        e18_status = f"load_failed: {exc}"

    # 3. V2.2-125k (same architecture as V2.3 protocol)
    v22_model = build_from_protocol(proto).eval()
    v22_model.load_state_dict(torch.load(V22_WEIGHTS, map_location="cpu", weights_only=True))
    v22_model.eval()

    # 4. V2.3-200k
    v23_model = build_from_protocol(proto).eval()
    v23_model.load_state_dict(torch.load(V23_WEIGHTS, map_location="cpu", weights_only=True))
    v23_model.eval()

    return ar_model, e18_model, e18_status, v22_model, v23_model


@torch.inference_mode()
def run_ar(ar_model, feat, seed: int, samples: int = SAMPLES):
    f = dict(feat)
    native = f["S"]
    f["S"] = torch.full_like(native, 20)  # mask token
    order = torch.randn(
        (samples, native.shape[-1]),
        device=DEVICE,
        generator=torch.Generator(device=DEVICE).manual_seed(seed),
    )
    torch.manual_seed(seed)
    ar_input = dict(f, randn=order, batch_size=samples, temperature=0.1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tok = ar_model.sample(ar_input)["S"]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return tok, dt


@torch.inference_mode()
def run_e18(e18_model, feat, seed: int, samples: int = SAMPLES):
    f = dict(feat)
    f["S"] = torch.full_like(f["S"], e18_model.mask_token)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tok = sample_e18(e18_model, f, samples=samples, steps=20, seed=seed, inside=0.12, outside=0.29)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return tok, dt


@torch.inference_mode()
def run_v2(model, feat, seed: int, inside: float, outside: float, samples: int = SAMPLES):
    design = feat["mask"].bool() & feat["chain_mask"].bool()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    enc = model.encode(feat)
    torch.cuda.synchronize()
    te = time.perf_counter() - t0
    t1 = time.perf_counter()
    tok = model.sample_v2(
        enc, feat["mask"], design, samples=samples,
        inside=inside, outside=outside,
        rounds=3, refine_rounds=1, remask_frac=0.2, shell_bonus=0.0,
        seed=seed,
    )
    torch.cuda.synchronize()
    ts = time.perf_counter() - t1
    return tok, te + ts, te, ts


def time_stats(arr: list[float]) -> dict:
    a = np.asarray(arr, dtype=np.float64) * 1000.0
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 2),
        "median_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
    }


def benchmark_test140(ar_model, e18_model, v22_model, v23_model):
    panel_rows = [json.loads(l) for l in (F140_DIR / "common_panel.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    refs = {}
    for grp, fn in [("enzyme", "scoring_references_enzyme.jsonl"), ("nonenzyme", "scoring_references_nonenzyme.jsonl")]:
        refs[grp] = {r["key"]: r for r in (json.loads(l) for l in (F140_DIR / fn).read_text(encoding="utf-8-sig").splitlines() if l.strip())}

    cases = []
    for i, row in enumerate(panel_rows):
        cdir = F140_DIR / "cases" / row["key"]
        rec = load_record(cdir / "e18_input.npz")
        mapping = json.loads((cdir / "alignment.json").read_text(encoding="utf-8"))
        cl = mapping["input_chain_order"].index(mapping["target_chain"])
        cases.append((i, row, rec, cl, refs[row["test_group"]][row["key"]]))

    print(f"[test140] Loaded {len(cases)} cases. Warming up on 3 cases...", flush=True)
    for _, _, rec, _, _ in cases[:3]:
        f = structure_to_feature_dict(rec, DEVICE)
        run_ar(ar_model, f, 999)
        if e18_model is not None:
            run_e18(e18_model, f, 999)
        run_v2(v22_model, f, 999, 0.27, 0.41)
        run_v2(v23_model, f, 999, 0.28, 0.43)

    timings = defaultdict(list)
    v2_split = defaultdict(lambda: {"enc": [], "samp": []})
    scores_by_model = defaultdict(dict)
    pairs = np.triu_indices(SAMPLES, k=1)

    for idx_i, row, rec, cl, ref in cases:
        f = structure_to_feature_dict(rec, DEVICE)
        ch_idx = (f["chain_labels"][0] == cl).nonzero().flatten()
        key = row["key"]
        seed = SEED_BASE + idx_i

        # AR
        tok_ar, dt_ar = run_ar(ar_model, f, seed)
        timings["official_ligandmpnn_ar"].append(dt_ar)
        # E18
        if e18_model is not None:
            tok_e18, dt_e18 = run_e18(e18_model, f, seed)
            timings["e18_nov27_arch"].append(dt_e18)
        else:
            tok_e18 = None
        # V2.2
        tok_v22, dt_v22, te22, ts22 = run_v2(v22_model, f, seed, 0.27, 0.41)
        timings["v2_2_125k"].append(dt_v22)
        v2_split["v2_2_125k"]["enc"].append(te22)
        v2_split["v2_2_125k"]["samp"].append(ts22)
        # V2.3
        tok_v23, dt_v23, te23, ts23 = run_v2(v23_model, f, seed, 0.28, 0.43)
        timings["v2_3_200k"].append(dt_v23)
        v2_split["v2_3_200k"]["enc"].append(te23)
        v2_split["v2_3_200k"]["samp"].append(ts23)

        model_toks = [
            ("official_ligandmpnn_ar", tok_ar),
            ("v2_2_125k", tok_v22),
            ("v2_3_200k", tok_v23),
        ]
        if tok_e18 is not None:
            model_toks.append(("e18_nov27_arch", tok_e18))

        for mname, tok_gpu in model_toks:
            tok = tok_gpu[:, ch_idx].cpu().numpy()
            seqs = ["".join(AA[t] for t in s) for s in tok]
            vals = score_panel({key: ref}, {mname: {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, SAMPLES)["cases"][0]["models"][mname]
            vals["chain_diversity"] = float((tok[pairs[0]] != tok[pairs[1]]).mean())
            scores_by_model[mname][key] = {"group": row["test_group"], "family": row["family_id"], "metrics": vals}

        if (idx_i + 1) % 35 == 0 or (idx_i + 1) == len(cases):
            print(f"[test140] {idx_i+1}/{len(cases)} done", flush=True)

    # Summarize timings & speedups
    ar_mean = mean(timings["official_ligandmpnn_ar"])
    t_summary = {}
    for mname, arr in timings.items():
        st = time_stats(arr)
        st["speedup_vs_ar_mean"] = round(ar_mean / mean(arr), 2)
        st["speedup_vs_ar_median"] = round(median(timings["official_ligandmpnn_ar"]) / median(arr), 2)
        if mname in v2_split:
            st["encode_mean_ms"] = round(mean(v2_split[mname]["enc"]) * 1000.0, 2)
            st["sample_mean_ms"] = round(mean(v2_split[mname]["samp"]) * 1000.0, 2)
        t_summary[mname] = st

    # Summarize scores
    mkeys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    s_med, s_macro = {}, {}
    for grp in ("enzyme", "nonenzyme"):
        s_med[grp], s_macro[grp] = {}, {}
        for mname, kmap in scores_by_model.items():
            gkeys = [k for k, v in kmap.items() if v["group"] == grp]
            s_med[grp][mname] = {mk: round(median(kmap[k]["metrics"][mk] for k in gkeys), 5) for mk in mkeys}
            by_fam = defaultdict(list)
            for k in gkeys:
                by_fam[kmap[k]["family"]].append(k)
            s_macro[grp][mname] = {
                mk: round(mean(median(kmap[fk]["metrics"][mk] for fk in fks) for fks in by_fam.values()), 5)
                for mk in mkeys
            }

    return {"timings_5090": t_summary, "structure_medians": s_med, "macro_family_averages": s_macro}


def benchmark_val_v3(ar_model, e18_model, v22_model, v23_model):
    rows = [json.loads(l) for l in VAL_V3_RESOLVED.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = torch.triu_indices(SAMPLES, SAMPLES, offset=1, device=DEVICE)
    per_model = defaultdict(list)
    print(f"[val_v3] Evaluating {len(rows)} crystal enzymes across all 4 models...", flush=True)

    for i, r in enumerate(rows):
        rec = load_record(V3_ROOT / r["npz_relpath"])
        feat = structure_to_feature_dict(rec, DEVICE)
        native = feat["S"]
        tcl = r["target_chain_labels"]
        score_mask = feat["mask"].bool() & torch.isin(feat["chain_labels"], torch.tensor(tcl, dtype=torch.long, device=DEVICE))
        score_mask = score_mask & (native >= 0) & (native < 20)
        pos = torch.tensor(
            [int(p) for p in r["pocket_positions_global"] if 0 <= int(p) < native.shape[1] and bool(score_mask[0, int(p)])],
            dtype=torch.long,
            device=DEVICE,
        )
        cm = score_mask[0]
        seed = SEED_BASE + i

        # Set chain_mask to target chains for fair design mask on multi-chain enzymes
        feat_design = dict(feat)
        feat_design["chain_mask"] = score_mask.float()

        tok_ar, _ = run_ar(ar_model, feat_design, seed)
        tok_v22, _, _, _ = run_v2(v22_model, feat_design, seed, 0.27, 0.41)
        tok_v23, _, _, _ = run_v2(v23_model, feat_design, seed, 0.28, 0.43)
        runs = [
            ("official_ligandmpnn_ar", tok_ar),
            ("v2_2_125k", tok_v22),
            ("v2_3_200k", tok_v23),
        ]
        if e18_model is not None:
            tok_e18, _ = run_e18(e18_model, feat_design, seed)
            runs.append(("e18_nov27_arch", tok_e18))

        for mname, tok in runs:
            m = val_metrics(tok, native, cm, pos, pairs)
            per_model[mname].append({
                "key": r["key"],
                "val_subset": r["val_subset"],
                "modality": r["modality"],
                "ec1": str(r.get("ec1", "?")),
                **m,
            })

        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            print(f"[val_v3] {i+1}/{len(rows)} done", flush=True)

    mkeys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")

    def agg(items):
        return {
            "n": len(items),
            "median": {k: round(median(x[k] for x in items), 5) for k in mkeys},
            "mean": {k: round(mean(x[k] for x in items), 5) for k in mkeys},
        }

    summary = {}
    for mname, items in per_model.items():
        by_sub = defaultdict(list)
        by_mod = defaultdict(list)
        by_ec = defaultdict(list)
        for it in items:
            by_sub[it["val_subset"]].append(it)
            by_mod[it["modality"]].append(it)
            by_ec[it["ec1"]].append(it)
        summary[mname] = {
            "overall": agg(items),
            "by_subset": {k: agg(v) for k, v in sorted(by_sub.items())},
            "by_modality": {k: agg(v) for k, v in sorted(by_mod.items())},
            "by_ec1": {k: agg(v) for k, v in sorted(by_ec.items())},
        }
    return summary


def main():
    t0 = time.monotonic()
    gpu_name = torch.cuda.get_device_name(DEVICE)
    print(f"=== Fair Same-Card Benchmark on {gpu_name} ===", flush=True)
    ar_model, e18_model, e18_status, v22_model, v23_model = load_models()
    print(f"Models loaded. E18 status: {e18_status}", flush=True)

    res_140 = benchmark_test140(ar_model, e18_model, v22_model, v23_model)
    res_v3 = benchmark_val_v3(ar_model, e18_model, v22_model, v23_model)

    report = {
        "device": gpu_name,
        "torch_version": torch.__version__,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "checkpoints": {
            "official_ligandmpnn_ar": {"path": str(AR_WEIGHTS), "sha256": sha256_file(AR_WEIGHTS), "temp": "T=0.1"},
            "e18_nov27_arch": {
                "path": str(E18_WEIGHTS),
                "sha256": sha256_file(E18_WEIGHTS),
                "status": e18_status,
                "note": "Exact Nov-27 E18 architecture checkpoint on 10666 (formal 627e77d9 resides on offline 10668); exact architecture/steps=20 timing match",
                "temp": "T=0.12/0.29, steps=20",
            },
            "v2_2_125k": {"path": str(V22_WEIGHTS), "sha256": sha256_file(V22_WEIGHTS), "temp": "T=0.27/0.41, 3+1"},
            "v2_3_200k": {"path": str(V23_WEIGHTS), "sha256": sha256_file(V23_WEIGHTS), "temp": "T=0.28/0.43, 3+1"},
        },
        "test140_same_card_5090": res_140,
        "val_v3_294_breakdown": res_v3,
    }
    out_json = OUT_DIR / "fair_5090_and_valv3_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full report to {out_json}", flush=True)
    print(json.dumps({"timings_5090": res_140["timings_5090"]}, indent=2), flush=True)
    print("\n--- val_v3 overall pocket median/mean ---", flush=True)
    for m, d in res_v3.items():
        ov = d["overall"]
        print(f"  {m:24s}: pkt_med={ov['median']['pocket_recovery']*100:.2f}% pkt_mean={ov['mean']['pocket_recovery']*100:.2f}% chn_mean={ov['mean']['chain_recovery']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
