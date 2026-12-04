"""Calibrate (val128 fine_tier + 3-seed) and score (test140: 80 enzymes + 60 non-enzymes) for LigandChorus V2.3 on .60."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
PEER = REPO / "reproduction/2026-11-27"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import digest, metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE
from ligandchorus.benchmark import AA, read_rows, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.validation import load_validation
from reproduction.plan1_formal.run import DEVICE, dump, gpu, read
from reproduction.v2_enzyme.eval import (
    BASE_GRID,
    EXPANDED_GRID,
    EXTRA_SEED_OFFSETS,
    build_from_protocol,
    decode_params_from_protocol,
    eval_grid,
    pick_best,
    suggest_fine_grid,
    summarize_rows,
)


def discover_v23_candidates(out: Path, spec: str):
    wanted = []
    if spec == "auto":
        for p in sorted(out.glob("v2_step*.pt"), key=lambda x: int(re.search(r"step(\d+)", x.stem).group(1))):
            wanted.append((p.stem[3:], p))
        for tag in ("best", "best_val128", "last"):
            p = out / f"v2_{tag}.pt"
            if p.is_file():
                wanted.append((tag, p))
    else:
        for tag in (x.strip() for x in spec.split(",") if x.strip()):
            p = out / f"v2_{tag}.pt"
            wanted.append((tag, p))

    sel = read(out / "selection.json") if (out / "selection.json").is_file() else {}
    step_v3 = int(sel.get("val_v3", {}).get("step", 10**9))
    step_128 = int(sel.get("val128", {}).get("step", 10**9))
    dedup, ordered = {}, []
    for tag, path in wanted:
        sha = digest(path)
        if sha in dedup:
            dedup[sha]["aliases"].append(tag)
            continue
        m = re.match(r"step(\d+)$", tag)
        if m:
            step = int(m.group(1))
        elif tag == "best":
            step = step_v3
        elif tag == "best_val128":
            step = step_128
        else:
            step = 10**9
        entry = {"tag": tag, "aliases": [tag], "path": path, "sha256": sha, "step": step}
        dedup[sha] = entry
        ordered.append(entry)
    ordered.sort(key=lambda r: (r["step"], r["tag"]))
    return ordered


def run_calibrate(args):
    t0 = time.monotonic()
    out = args.out.resolve()
    protocol = read(out / "protocol.json")
    cal_cfg = read(PEER / "configs/calibration.json")

    ar_rows = [
        json.loads(s)["ar_reference"]
        for s in args.ar_ref.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    peer_ar = read(PEER / "results/calibration_summary.json")["official_ligandmpnn"]

    enzyme_combined = args.val128_dir / "structures_enzyme_and_val.jsonl"
    enzyme_targets = args.val128_dir / "train_enzyme_targets.jsonl"
    val_panel = args.val128_dir / "validation.jsonl"
    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, args.shard_root)
    cases = load_validation(val_panel, enzyme_combined, store, entries)
    if args.smoke:
        cases = cases[:2]
        ar_ref = {k: mean(r[k] for r in ar_rows[:2]) for k in ar_rows[0]}
    else:
        ar_ref = peer_ar

    model = build_from_protocol(protocol)
    pairs = torch.triu_indices(10, 10, 1, device=DEVICE)
    dparams = decode_params_from_protocol(protocol)
    base_seed = int(cal_cfg["base_seed"])

    base_cfgs = (
        {"0.18_0.24": (0.18, 0.24), "0.24_0.29": (0.24, 0.29)}
        if args.smoke
        else {f"{a:.2f}_{b:.2f}": (a, b) for a in BASE_GRID for b in BASE_GRID}
    )
    extra_cfgs = (
        {"0.08_0.24": (0.08, 0.24)}
        if args.smoke
        else {f"{a:.2f}_{b:.2f}": (a, b) for a in EXPANDED_GRID for b in EXPANDED_GRID if f"{a:.2f}_{b:.2f}" not in base_cfgs}
    )

    cands = discover_v23_candidates(out, args.candidates)
    existing_map = {}
    if args.reuse_existing and (out / "calibration_v2.json").is_file():
        prev = read(out / "calibration_v2.json")
        if prev.get("decode_params") == dparams:
            for r in prev.get("all_candidates", []):
                existing_map[(r["weight_sha256"], r["name"])] = r
            print(json.dumps({"event": "calibrate_reuse", "reused_rows": len(existing_map)}), flush=True)

    print(json.dumps({"event": "calibrate_start", "candidates": [c["path"].name for c in cands], "dparams": dparams}), flush=True)
    base_rows = []
    for c in cands:
        missing = {k: v for k, v in base_cfgs.items() if (c["sha256"], k) not in existing_map}
        for k in base_cfgs:
            if (c["sha256"], k) in existing_map:
                base_rows.append(existing_map[(c["sha256"], k)])
        if missing:
            sc = eval_grid(model, c, cases, missing, base_seed, pairs, dparams=dparams, label="base_6x6")
            base_rows.extend(summarize_rows(sc, ar_ref, c, missing, "base_6x6"))

    base_sel, _ = pick_best(base_rows)
    hit_edge = base_sel["inside"] in (min(BASE_GRID), max(BASE_GRID)) or base_sel["outside"] in (min(BASE_GRID), max(BASE_GRID))
    need_exp = (not args.no_expand) and (not base_sel["within_one_pp"] or hit_edge)

    exp_rows = []
    if need_exp:
        for c in cands:
            missing = {k: v for k, v in extra_cfgs.items() if (c["sha256"], k) not in existing_map}
            for k in extra_cfgs:
                if (c["sha256"], k) in existing_map:
                    exp_rows.append(existing_map[(c["sha256"], k)])
            if missing:
                sc = eval_grid(model, c, cases, missing, base_seed, pairs, dparams=dparams, label="expanded_tier")
                exp_rows.extend(summarize_rows(sc, ar_ref, c, missing, "expanded_tier"))

    coarse_rows = base_rows + exp_rows
    coarse_sel, _ = pick_best(coarse_rows)
    # Always run fine_tier when not smoke to match V2.2-125k precision around diversity target
    need_fine = (not args.smoke) and (not args.no_expand)
    fine_rows = []
    if need_fine:
        for c in cands:
            c_rows = [r for r in coarse_rows if r["weight_sha256"] == c["sha256"]]
            seen = {r["name"] for r in c_rows}
            fine_cfgs = suggest_fine_grid(c_rows, ar_ref, seen)
            missing = {k: v for k, v in fine_cfgs.items() if (c["sha256"], k) not in existing_map}
            for k in fine_cfgs:
                if (c["sha256"], k) in existing_map:
                    fine_rows.append(existing_map[(c["sha256"], k)])
            if missing:
                sc = eval_grid(model, c, cases, missing, base_seed, pairs, dparams=dparams, label="fine_tier")
                fine_rows.extend(summarize_rows(sc, ar_ref, c, missing, "fine_tier"))

    all_rows = coarse_rows + fine_rows
    final_sel, all_feas = pick_best(all_rows)

    close = (
        [r for r in all_feas if (all_feas[0]["pocket_recovery"] - r["pocket_recovery"]) * 100.0 <= 0.5][:5]
        if all_feas
        else sorted(all_rows, key=lambda r: (r["max_absolute_gap_pp"], r["sum_absolute_gaps_pp"]))[:3]
    )
    by_sha = {c["sha256"]: c for c in cands}
    seed_checks = []
    for row in close:
        c = by_sha[row["weight_sha256"]]
        single = {row["name"]: (row["inside"], row["outside"])}
        per_s = [{
            "seed_base": base_seed,
            "pocket_recovery": row["pocket_recovery"],
            "max_absolute_gap_pp": row["max_absolute_gap_pp"],
            "within_one_pp": row["within_one_pp"],
        }]
        for off in EXTRA_SEED_OFFSETS:
            sc = eval_grid(model, c, cases, single, base_seed + off, pairs, dparams=dparams, label=f"3seed_{off}")
            sr = summarize_rows(sc, ar_ref, c, single, row["tier"])[0]
            per_s.append({
                "seed_base": base_seed + off,
                "pocket_recovery": sr["pocket_recovery"],
                "max_absolute_gap_pp": sr["max_absolute_gap_pp"],
                "within_one_pp": sr["within_one_pp"],
            })
        seed_checks.append({
            "checkpoint": row["checkpoint"],
            "name": row["name"],
            "mean_pocket_recovery_3seeds": mean(x["pocket_recovery"] for x in per_s),
            "mean_max_gap_pp_3seeds": mean(x["max_absolute_gap_pp"] for x in per_s),
            "all_3seeds_within_one_pp": all(x["within_one_pp"] for x in per_s),
            "per_seed": per_s,
        })

    dump(out / "calibration_v2.json", {
        "validation_structures": len(cases),
        "decode_params": dparams,
        "official_ligandmpnn_reference": ar_ref,
        "base_6x6_selected": base_sel,
        "expanded_triggered": need_exp,
        "fine_triggered": need_fine,
        "final_selected": final_sel,
        "three_seed_stability_check": seed_checks,
        "all_candidates": all_rows,
    })
    dump(out / "temperature_lock.json", {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "smoke": bool(args.smoke),
        "decode_params": dparams,
        "calibrated": final_sel,
        "base_6x6_selected": base_sel,
    })
    print(
        json.dumps(
            {
                "event": "calibrate_done",
                "elapsed_seconds": round(time.monotonic() - t0, 1),
                "selected": final_sel["checkpoint"],
                "temp": final_sel["name"],
                "pocket_rec": round(final_sel["pocket_recovery"], 5),
                "max_gap_pp": round(final_sel["max_absolute_gap_pp"], 3),
                "within_one_pp": final_sel["within_one_pp"],
            }
        ),
        flush=True,
    )


@torch.inference_mode()
def run_score(args):
    t0 = time.monotonic()
    out = args.out.resolve()
    protocol = read(out / "protocol.json")
    lock = read(out / "temperature_lock.json")["calibrated"]
    dparams = decode_params_from_protocol(protocol)

    f140 = args.formal_inputs_140.resolve()
    panel_path = f140 / "common_panel.jsonl"
    ref_enz_path = f140 / "scoring_references_enzyme.jsonl"
    ref_non_path = f140 / "scoring_references_nonenzyme.jsonl"
    assert digest(panel_path) == "0db87bfde49d33fddb25d9826b170191b6302db419b21c57d3f781242064658a"
    assert digest(ref_enz_path) == "7c284d33a26f1877840b81cbdb79921baf908ca0effbf4bc1956de5df00b72f9"
    assert digest(ref_non_path) == "96075839015476a0f20f34889a546ca1483558e6f2f964b354e6acddca7535d3"

    refs = {
        "enzyme": {r["key"]: r for r in (json.loads(l) for l in ref_enz_path.read_text(encoding="utf-8-sig").splitlines() if l.strip())},
        "nonenzyme": {r["key"]: r for r in (json.loads(l) for l in ref_non_path.read_text(encoding="utf-8-sig").splitlines() if l.strip())},
    }
    panel_rows = [json.loads(l) for l in panel_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    all_cases = [
        (i, row, f140 / "cases" / row["key"], refs[row["test_group"]][row["key"]])
        for i, row in enumerate(panel_rows)
    ]
    cases = (
        [next(c for c in all_cases if c[1]["test_group"] == "enzyme"),
         next(c for c in all_cases if c[1]["test_group"] == "nonenzyme")]
        if args.smoke else all_cases
    )

    model = build_from_protocol(protocol)
    w_path = out / lock["checkpoint"]
    assert digest(w_path) == lock["weight_sha256"]
    model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    model.eval()

    rows = {}
    enc_times, samp_times = {}, {}
    pairs = np.triu_indices(10, k=1)
    for orig_idx, row, folder, ref in cases:
        npz_path = folder / "e18_input.npz"
        aln_path = folder / "alignment.json"
        assert digest(npz_path) == row["e18_input_sha256"], f"NPZ SHA mismatch on {row['key']}"
        assert digest(aln_path) == row["alignment_sha256"], f"Alignment SHA mismatch on {row['key']}"
        mapping = read(aln_path)
        f = structure_to_feature_dict(load_record(npz_path), DEVICE)
        chain_label = mapping["input_chain_order"].index(mapping["target_chain"])
        idx = (f["chain_labels"][0] == chain_label).nonzero().flatten()

        torch.cuda.synchronize()
        te0 = time.perf_counter()
        enc = model.encode(f)
        torch.cuda.synchronize()
        enc_times[row["key"]] = round(time.perf_counter() - te0, 6)

        design = f["mask"].bool() & f["chain_mask"].bool()
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tok_gpu = model.sample_v2(
            enc, f["mask"], design, samples=10,
            inside=lock["inside"], outside=lock["outside"],
            rounds=dparams["rounds"],
            refine_rounds=dparams["refine_rounds"],
            remask_frac=dparams["remask_frac"],
            shell_bonus=dparams["shell_bonus"],
            seed=SEED_BASE + orig_idx,
        )
        torch.cuda.synchronize()
        samp_times[row["key"]] = round(time.perf_counter() - ts0, 6)

        tok = tok_gpu[:, idx].cpu().numpy()
        seqs = ["".join(AA[t] for t in s) for s in tok]
        key = row["key"]
        vals = score_panel({key: ref}, {"v2_3": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["v2_3"]
        vals["chain_diversity"] = float((tok[pairs[0]] != tok[pairs[1]]).mean())
        rows[key] = {"group": row["test_group"], "family": row["family_id"], "metrics": {"v2_3": vals}}

    peer_scores = read(PEER / "results/scores.json")
    mixed_scores = read(args.v1_scores)["cases"] if args.v1_scores.is_file() else {}
    v22_scores = read(args.v22_scores)["cases"] if args.v22_scores.is_file() else {}
    for g in ("enzyme", "nonenzyme"):
        for r in peer_scores[g]["cases"]:
            k = r["key"]
            if k in rows:
                rows[k]["metrics"]["official_ligandmpnn"] = r["models"]["ligandmpnn"]
                if k in mixed_scores:
                    rows[k]["metrics"]["v1_mixed_legacy"] = mixed_scores[k]["metrics"]["legacy_calibrated"]
                if k in v22_scores:
                    rows[k]["metrics"]["v2_2_125k"] = v22_scores[k]["metrics"]["v2"]

    metric_keys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    summary_med, summary_macro = {}, {}
    for g in sorted({r["group"] for r in rows.values()}):
        g_keys = [k for k, r in rows.items() if r["group"] == g]
        arms = list(rows[g_keys[0]]["metrics"].keys())
        summary_med[g] = {m: {k: median(rows[key]["metrics"][m][k] for key in g_keys) for k in metric_keys} for m in arms}
        by_fam = defaultdict(list)
        for k in g_keys:
            by_fam[rows[k]["family"]].append(k)
        summary_macro[g] = {
            m: {k: mean(median(rows[fk]["metrics"][m][k] for fk in fks) for fks in by_fam.values()) for k in metric_keys}
            for m in arms
        }

    dump(out / "scores.json", {
        "smoke": bool(args.smoke),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "checkpoint": lock["checkpoint"],
        "temperature": lock["name"],
        "decode_params": dparams,
        "structure_medians": summary_med,
        "macro_family_averages": summary_macro,
        "cases": rows,
    })
    dump(out / "timings.json", {
        "device": torch.cuda.get_device_name(DEVICE),
        "encode_seconds_mean": round(mean(enc_times.values()), 6),
        "sample_seconds_mean": round(mean(samp_times.values()), 6),
    })
    print(json.dumps({"event": "score_complete", "structure_medians": summary_med, "macro_family_averages": summary_macro}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "score"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val128-dir", type=Path, default=Path("/data_raid2/lyzhao/val128_panel"))
    p.add_argument("--shard-root", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/ligandmpnn_shards"))
    p.add_argument("--ar-ref", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/ar_ref/structure_metrics.jsonl"))
    p.add_argument("--formal-inputs-140", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/formal_inputs_140"))
    p.add_argument("--v1-scores", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/v1_mixed_formal/scores.json"))
    p.add_argument("--v22-scores", type=Path, default=Path("/data_raid2/yxhuang/data_mirror/v2_2_formal125k/scores.json"))
    p.add_argument("--candidates", type=str, default="auto")
    p.add_argument("--no-expand", action="store_true")
    p.add_argument("--reuse-existing", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.phase == "calibrate":
        run_calibrate(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
