"""Validation calibration (with live progress & 3-seed check), 140-panel scoring, and 59-family temporal scoring for V2/V2.1."""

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
MIXED_RESULTS = Path("/data_raid/yxhuang/ligandchorus_mixed_20261129/formal")
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import digest, metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE, rows_for_panel
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.validation import load_validation
from ligandchorus.v2_model import build_v2_model
from reproduction.enzyme_dataset_v2.loader import load_v2_temporal_test
from reproduction.plan1_formal.run import DEVICE, dump, gpu, read

BASE_GRID = [0.12, 0.18, 0.22, 0.24, 0.29, 0.36]
EXPANDED_GRID = [0.08, 0.12, 0.18, 0.22, 0.24, 0.29, 0.36, 0.45]
EXTRA_SEED_OFFSETS = (10000, 20000)


def decode_params_from_protocol(protocol: dict):
    return {
        "rounds": int(protocol.get("val_rounds", 3)),
        "refine_rounds": int(protocol.get("val_refine_rounds", 1)),
        "remask_frac": float(protocol.get("val_remask_frac", 0.20)),
        "shell_bonus": float(protocol.get("val_shell_bonus", -0.15)),
    }


def build_from_protocol(protocol: dict):
    return build_v2_model(
        DEVICE,
        num_decoder_layers=protocol["decoder_layers"],
        use_vcb=protocol["use_vcb"],
        unfreeze_encoder=protocol["unfreeze_encoder"],
        use_edge_update=protocol["use_edge_update"],
        clean_residual=bool(protocol.get("clean_residual", False)),
        decoder_dropout=float(protocol.get("decoder_dropout", 0.1)),
        shell_cb_cutoff=protocol["shell_cb_cutoff"],
        shell_cos_min=protocol["shell_cos_min"],
        shell_ca_cutoff=5.0,
    ).eval()


def discover_v2_candidates(out: Path, spec: str):
    wanted = []
    if spec == "auto":
        for p in sorted(out.glob("v2_step*.pt"), key=lambda x: int(re.search(r"step(\d+)", x.stem).group(1))):
            wanted.append((p.stem[3:], p))
        for tag in ("best", "last"):
            p = out / f"v2_{tag}.pt"
            if p.is_file():
                wanted.append((tag, p))
    else:
        for tag in (x.strip() for x in spec.split(",") if x.strip()):
            p = out / f"v2_{tag}.pt"
            wanted.append((tag, p))

    sel = read(out / "selection.json") if (out / "selection.json").is_file() else {}
    sel_step = int(sel.get("step", 10**9))
    dedup, ordered = {}, []
    for tag, path in wanted:
        sha = digest(path)
        if sha in dedup:
            dedup[sha]["aliases"].append(tag)
            continue
        m = re.match(r"step(\d+)$", tag)
        step = int(m.group(1)) if m else (sel_step if tag == "best" else 10**9)
        entry = {"tag": tag, "aliases": [tag], "path": path, "sha256": sha, "step": step}
        dedup[sha] = entry
        ordered.append(entry)
    ordered.sort(key=lambda r: (r["step"], r["tag"]))
    return ordered


@torch.inference_mode()
def eval_grid(model, cand, cases, configs, base_seed, pairs, *, dparams, label=""):
    t_c = time.monotonic()
    model.load_state_dict(torch.load(cand["path"], map_location="cpu", weights_only=True))
    model.eval()
    scores = defaultdict(list)
    for i, case in enumerate(cases):
        f = gpu(case.features)
        enc = model.encode(f)
        mask = f["mask"]
        design = mask.bool() & f["chain_mask"].bool()
        cm = case.chain_mask[0].to(DEVICE)
        pp = case.pocket_positions.to(DEVICE)
        for name, (a, b) in configs.items():
            tok = model.sample_v2(
                enc, mask, design, samples=10, inside=a, outside=b,
                rounds=dparams["rounds"],
                refine_rounds=dparams["refine_rounds"],
                remask_frac=dparams["remask_frac"],
                shell_bonus=dparams["shell_bonus"],
                seed=base_seed + i,
            )
            scores[name].append(val_metrics(tok, f["S"], cm, pp, pairs))
    print(
        json.dumps(
            {
                "event": "calibrate_progress",
                "stage": label,
                "checkpoint": cand["path"].name,
                "configs": len(configs),
                "cases": len(cases),
                "elapsed_sec": round(time.monotonic() - t_c, 1),
            }
        ),
        flush=True,
    )
    return scores


def summarize_rows(per_cfg, ar_ref, cand, configs, tier):
    rows = []
    for name, (a, b) in configs.items():
        srows = per_cfg[name]
        am = {k: mean(r[k] for r in srows) for k in srows[0]}
        amed = {k: median(r[k] for r in srows) for k in srows[0]}
        gaps = {
            "chain_diversity": 100.0 * (am["chain_diversity"] - ar_ref["chain_diversity"]),
            "pocket_diversity": 100.0 * (am["pocket_diversity"] - ar_ref["pocket_diversity"]),
        }
        devs = [abs(gaps["chain_diversity"]), abs(gaps["pocket_diversity"])]
        rows.append({
            "candidate_tag": cand["tag"],
            "checkpoint": cand["path"].name,
            "weight_sha256": cand["sha256"],
            "step": cand["step"],
            "tier": tier,
            "name": name,
            "inside": a,
            "outside": b,
            **am,
            "pocket_recovery_median": amed["pocket_recovery"],
            "chain_recovery_median": amed["chain_recovery"],
            "diversity_gaps_pp": gaps,
            "max_absolute_gap_pp": max(devs),
            "sum_absolute_gaps_pp": sum(devs),
            "within_one_pp": max(devs) <= 1.0,
        })
    return rows


def pick_best(rows):
    feas = [r for r in rows if r["within_one_pp"]]
    if feas:
        feas.sort(key=lambda r: (-r["pocket_recovery"], r["max_absolute_gap_pp"], r["sum_absolute_gaps_pp"], r["step"], r["inside"], r["outside"]))
        return feas[0], feas
    ordered = sorted(rows, key=lambda r: (r["max_absolute_gap_pp"], r["sum_absolute_gaps_pp"], -r["pocket_recovery"], r["step"], r["inside"], r["outside"]))
    return ordered[0], []


def _interp_1d(points, target):
    pts = sorted(points, key=lambda x: x[0])
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if (v0 <= target <= v1) or (v1 <= target <= v0):
            if abs(v1 - v0) < 1e-9:
                return 0.5 * (t0 + t1)
            return t0 + (target - v0) / (v1 - v0) * (t1 - t0)
    return min(pts, key=lambda x: abs(x[1] - target))[0]


def suggest_fine_grid(cand_rows, ar_ref, seen_names):
    """Deterministically interpolate (inside*, outside*) from coarse validation grid and build a 4x3 local fine grid."""
    by_out = defaultdict(list)
    for r in cand_rows:
        by_out[r["outside"]].append(r)
    out_pts = [
        (b, min(rs, key=lambda r: abs(r["pocket_diversity"] - ar_ref["pocket_diversity"]))["chain_diversity"])
        for b, rs in by_out.items()
    ]
    b_star = _interp_1d(out_pts, ar_ref["chain_diversity"])
    near_b = min(by_out.keys(), key=lambda b: abs(b - b_star))
    in_pts = [(r["inside"], r["pocket_diversity"]) for r in by_out[near_b]]
    a_star = _interp_1d(in_pts, ar_ref["pocket_diversity"])

    a_cands = sorted({round(max(0.05, a_star + d), 2) for d in (-0.02, -0.01, 0.0, 0.01)})
    b_cands = sorted({round(max(0.05, b_star + d), 2) for d in (-0.01, 0.0, 0.01)})
    return {
        f"{a:.2f}_{b:.2f}": (a, b)
        for a in a_cands
        for b in b_cands
        if f"{a:.2f}_{b:.2f}" not in seen_names
    }


def run_calibrate(args):
    t0 = time.monotonic()
    out = args.out.resolve()
    protocol = read(out / "protocol.json")
    ds_dir = args.dataset.resolve()
    ds_meta = read(ds_dir / "dataset.json")
    cal_cfg = read(PEER / "configs/calibration.json")

    ar_file = Path(ds_meta["shared_readonly_assets"]["calibration_ar_reference_metrics"])
    ar_rows = [json.loads(s)["ar_reference"] for s in ar_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    peer_ar = read(PEER / "results/calibration_summary.json")["official_ligandmpnn"]

    enzyme_combined = ds_dir / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = ds_dir / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = ds_dir / ds_meta["partitions"]["validation"]["targets"]
    shard_root = Path(ds_meta["shared_readonly_assets"]["training_shard_root"])

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, shard_root)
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

    cands = discover_v2_candidates(out, args.candidates)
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
    need_fine = (not args.smoke) and (not args.no_expand) and (not coarse_sel["within_one_pp"])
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
    config = read(PEER / "configs/resident_benchmark.json")

    model = build_from_protocol(protocol)
    w_path = out / lock["checkpoint"]
    assert digest(w_path) == lock["weight_sha256"]
    model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    model.eval()

    all_cases = list(enumerate(rows_for_panel(config)))
    cases = (
        [next(c for c in all_cases if c[1][0]["test_group"] == "enzyme"),
         next(c for c in all_cases if c[1][0]["test_group"] == "nonenzyme")]
        if args.smoke else all_cases
    )

    rows = {}
    enc_times, samp_times = {}, {}
    pairs = np.triu_indices(10, k=1)
    for orig_idx, (row, folder, ref) in cases:
        mapping = read(folder / "alignment.json")
        f = structure_to_feature_dict(load_record(folder / row["npz_name"]), DEVICE)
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
        vals = score_panel({key: ref}, {"v2": {key: {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}}}, 10)["cases"][0]["models"]["v2"]
        vals["chain_diversity"] = float((tok[pairs[0]] != tok[pairs[1]]).mean())
        rows[key] = {"group": row["test_group"], "family": row["family_id"], "metrics": {"v2": vals}}

    peer_scores = read(PEER / "results/scores.json")
    mixed_scores = read(MIXED_RESULTS / "scores.json")["cases"] if (MIXED_RESULTS / "scores.json").is_file() else {}
    for g in ("enzyme", "nonenzyme"):
        for r in peer_scores[g]["cases"]:
            k = r["key"]
            if k in rows:
                rows[k]["metrics"]["official_ligandmpnn"] = r["models"]["ligandmpnn"]
                if k in mixed_scores:
                    rows[k]["metrics"]["v1_mixed_legacy"] = mixed_scores[k]["metrics"]["legacy_calibrated"]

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


@torch.inference_mode()
def run_score_temporal(args):
    """Score locked V2/V2.1 model on the sealed 59-family post-2025-08 temporal enzyme blind test."""
    t0 = time.monotonic()
    out = args.out.resolve()
    protocol = read(out / "protocol.json")
    lock = read(out / "temperature_lock.json")["calibrated"]
    dparams = decode_params_from_protocol(protocol)

    ds_v2 = args.enzyme_dataset_v2.resolve()
    ds_meta = read(ds_v2)
    cases_root = Path(ds_meta["partitions"]["test_new_temporal_enzyme"]["cases_root"])
    panel, refs = load_v2_temporal_test(ds_v2, verify_sha256=True)
    if args.smoke:
        panel = panel[:2]

    model = build_from_protocol(protocol)
    w_path = out / lock["checkpoint"]
    assert digest(w_path) == lock["weight_sha256"]
    model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    model.eval()

    preds = {}
    per_case = {}
    pairs = np.triu_indices(10, k=1)
    for idx_i, row in enumerate(panel):
        key = row["key"]
        pdb_id = row.get("pdb_id", key.split("_")[0]).lower()
        folder = cases_root / pdb_id
        mapping = read(folder / "alignment.json")
        f = structure_to_feature_dict(load_record(folder / "e18_input.npz"), DEVICE)
        chain_label = mapping["input_chain_order"].index(mapping["target_chain"])
        idx = (f["chain_labels"][0] == chain_label).nonzero().flatten()

        enc = model.encode(f)
        design = f["mask"].bool() & f["chain_mask"].bool()
        tok_gpu = model.sample_v2(
            enc, f["mask"], design, samples=10,
            inside=lock["inside"], outside=lock["outside"],
            rounds=dparams["rounds"],
            refine_rounds=dparams["refine_rounds"],
            remask_frac=dparams["remask_frac"],
            shell_bonus=dparams["shell_bonus"],
            seed=SEED_BASE + idx_i,
        )
        tok = tok_gpu[:, idx].cpu().numpy()
        seqs = ["".join(AA[t] for t in s) for s in tok]
        ref = refs[key]
        preds[key] = {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}
        vals = score_panel({key: ref}, {"v2": {key: preds[key]}}, 10)["cases"][0]["models"]["v2"]
        vals["chain_diversity"] = float((tok[pairs[0]] != tok[pairs[1]]).mean())
        per_case[key] = {"stratum": row["stratum"], "ec1": row.get("primary_ec1"), "metrics": vals}

    metric_keys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")
    summary = {
        "all_59_median": {k: median(v["metrics"][k] for v in per_case.values()) for k in metric_keys},
        "all_59_mean": {k: mean(v["metrics"][k] for v in per_case.values()) for k in metric_keys},
    }
    org_cases = [v for v in per_case.values() if v["stratum"] == "organic_ligand"]
    if org_cases:
        summary["organic_median"] = {k: median(v["metrics"][k] for v in org_cases) for k in metric_keys}
        summary["organic_mean"] = {k: mean(v["metrics"][k] for v in org_cases) for k in metric_keys}

    dump(out / "temporal_test_scores.json", {
        "smoke": bool(args.smoke),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "checkpoint": lock["checkpoint"],
        "temperature": lock["name"],
        "decode_params": dparams,
        "summary": summary,
        "cases": per_case,
    })
    with (out / "temporal_test_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for key in preds:
            fh.write(json.dumps(preds[key]) + "\n")
    print(json.dumps({"event": "score_temporal_complete", "summary": summary}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "score", "score-temporal"))
    p.add_argument("--dataset", type=Path, default=Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129"))
    p.add_argument("--enzyme-dataset-v2", type=Path, default=Path("/data_raid/lyzhao/enzyme_dataset_v2_20261130/manifests/dataset_v2.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=str, default="auto")
    p.add_argument("--no-expand", action="store_true")
    p.add_argument("--reuse-existing", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.phase == "calibrate":
        run_calibrate(args)
    elif args.phase == "score":
        run_score(args)
    else:
        run_score_temporal(args)


if __name__ == "__main__":
    main()
