"""Validation-only checkpoint/temperature calibration and frozen 140-structure scoring for mixed-stage models."""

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
TWO_STAGE_RESULTS = REPO / "reproduction/two_stage/results"
sys.path[:0] = [str(REPO), str(PEER / "scripts")]

from calibrate import digest, metrics as val_metrics
from e18_formal_benchmark_runner import SEED_BASE, rows_for_panel
from ligandchorus.benchmark import AA, score_panel
from ligandchorus.features import load_record, structure_to_feature_dict
from ligandchorus.model import build_model
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.validation import load_validation
from reproduction.plan1_formal.run import DEVICE, MODES, blind_encode, draw, dump, gpu, read

BASE_GRID = [0.12, 0.18, 0.22, 0.24, 0.29, 0.36]
EXPANDED_EXTRA = [0.08, 0.45]
EXPANDED_GRID = sorted(set(BASE_GRID + EXPANDED_EXTRA))
FIXED_TEMPS = (0.29, 0.24)
EXTRA_SEED_OFFSETS = (10000, 20000)


def step_order(tag: str) -> int:
    if tag == "best":
        return -2
    if tag == "last":
        return 10**9
    m = re.match(r"step(\d+)$", tag)
    return int(m.group(1)) if m else 10**8


def discover_candidates(out: Path, mode: str, spec: str):
    """Discover candidate checkpoints for `mode`, deduplicated by weight SHA-256."""
    wanted = []
    if spec == "auto":
        for p in sorted(out.glob(f"{mode}_step*.pt"), key=lambda x: step_order(x.stem[len(mode) + 1 :])):
            wanted.append((p.stem[len(mode) + 1 :], p))
        for tag in ("best", "last"):
            p = out / f"{mode}_{tag}.pt"
            if p.is_file():
                wanted.append((tag, p))
    else:
        for tag in (x.strip() for x in spec.split(",") if x.strip()):
            p = out / f"{mode}_{tag}.pt"
            if not p.is_file():
                raise FileNotFoundError(f"Requested candidate checkpoint not found: {p}")
            wanted.append((tag, p))

    # Read selection.json so we know the real step of `best`
    sel_step = None
    sel_path = out / "selection.json"
    if sel_path.is_file():
        sel = read(sel_path)
        if mode in sel:
            sel_step = int(sel[mode]["step"])

    dedup = {}
    ordered = []
    for tag, path in wanted:
        sha = digest(path)
        if sha in dedup:
            dedup[sha]["aliases"].append(tag)
            if tag == "best":
                dedup[sha]["is_best"] = True
            if tag == "last":
                dedup[sha]["is_last"] = True
            continue
        m = re.match(r"step(\d+)$", tag)
        step = int(m.group(1)) if m else (sel_step if tag == "best" and sel_step is not None else 10**9)
        entry = {
            "tag": tag,
            "aliases": [tag],
            "path": path,
            "sha256": sha,
            "step": step,
            "is_best": tag == "best",
            "is_last": tag == "last",
        }
        dedup[sha] = entry
        ordered.append(entry)

    if not ordered:
        raise FileNotFoundError(f"No candidate checkpoints found for mode={mode} in {out}")
    ordered.sort(key=lambda r: (r["step"], r["tag"]))
    return ordered


def summarize_candidate_rows(per_config_rows, ar_ref, candidate, configs, tier_name):
    rows = []
    for name, (inside, outside) in configs.items():
        struct_rows = per_config_rows[name]
        agg_mean = {k: mean(r[k] for r in struct_rows) for k in struct_rows[0]}
        agg_med = {k: median(r[k] for r in struct_rows) for k in struct_rows[0]}
        gaps = {
            "chain_diversity": 100.0 * (agg_mean["chain_diversity"] - ar_ref["chain_diversity"]),
            "pocket_diversity": 100.0 * (agg_mean["pocket_diversity"] - ar_ref["pocket_diversity"]),
        }
        devs = [abs(gaps["chain_diversity"]), abs(gaps["pocket_diversity"])]
        rows.append(
            {
                "candidate_tag": candidate["tag"],
                "candidate_aliases": candidate["aliases"],
                "checkpoint": candidate["path"].name,
                "weight_sha256": candidate["sha256"],
                "step": candidate["step"],
                "tier": tier_name,
                "name": name,
                "inside": inside,
                "outside": outside,
                "chain_diversity": agg_mean["chain_diversity"],
                "pocket_diversity": agg_mean["pocket_diversity"],
                "chain_recovery": agg_mean["chain_recovery"],
                "pocket_recovery": agg_mean["pocket_recovery"],
                "pocket_recovery_median": agg_med["pocket_recovery"],
                "chain_recovery_median": agg_med["chain_recovery"],
                "diversity_gaps_pp": gaps,
                "max_absolute_gap_pp": max(devs),
                "sum_absolute_gaps_pp": sum(devs),
                "within_one_pp": max(devs) <= 1.0,
            }
        )
    return rows


def select_best_row(rows):
    """Select max pocket_recovery within <=1 pp diversity tolerance; fallback to smallest max gap."""
    feasible = [r for r in rows if r["within_one_pp"]]
    if feasible:
        feasible.sort(
            key=lambda r: (
                -r["pocket_recovery"],
                r["max_absolute_gap_pp"],
                r["sum_absolute_gaps_pp"],
                r["step"],
                r["inside"],
                r["outside"],
            )
        )
        return feasible[0], feasible
    ordered = sorted(
        rows,
        key=lambda r: (
            r["max_absolute_gap_pp"],
            r["sum_absolute_gaps_pp"],
            -r["pocket_recovery"],
            r["step"],
            r["inside"],
            r["outside"],
        ),
    )
    return ordered[0], []


@torch.inference_mode()
def evaluate_grid_for_candidate(model, mode, candidate, validation, configs, base_seed, pairs):
    model.load_state_dict(torch.load(candidate["path"], map_location="cpu", weights_only=True))
    model.eval()
    scores = defaultdict(list)
    for i, (case, enc_cpu) in enumerate(validation):
        f = gpu(case.features)
        enc = tuple(x.to(DEVICE) for x in enc_cpu)
        chain_mask = case.chain_mask[0].to(DEVICE)
        pocket = case.pocket_positions.to(DEVICE)
        for name, (inside, outside) in configs.items():
            tokens = draw(model, f, enc, mode, base_seed + i, inside, outside)
            scores[name].append(val_metrics(tokens, f["S"], chain_mask, pocket, pairs))
    return scores


@torch.inference_mode()
def run_calibrate(args):
    t0 = time.monotonic()
    ds_dir = args.dataset.resolve()
    ds_meta = read(ds_dir / "dataset.json")
    protocol = read(PEER / "configs/calibration.json")

    ar_file = Path(ds_meta["shared_readonly_assets"]["calibration_ar_reference_metrics"])
    ar_rows = [json.loads(s)["ar_reference"] for s in ar_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    peer_ar = read(PEER / "results/calibration_summary.json")["official_ligandmpnn"]
    assert len(ar_rows) == 128 and all(
        abs(mean(r[k] for r in ar_rows) - v) < 1e-10 for k, v in peer_ar.items()
    )

    enzyme_combined = ds_dir / ds_meta["partitions"]["enzyme"]["legacy_combined_manifest"]
    enzyme_targets = ds_dir / ds_meta["partitions"]["enzyme"]["targets"]
    val_panel = ds_dir / ds_meta["partitions"]["validation"]["targets"]
    shard_root = Path(ds_meta["shared_readonly_assets"]["training_shard_root"])
    encoder_weights = Path(ds_meta["shared_readonly_assets"]["official_ligandmpnn_weights"])

    model = build_model(DEVICE).eval()
    model.ligandmpnn.load_state_dict(
        torch.load(encoder_weights, map_location="cpu", weights_only=True)["model_state_dict"]
    )

    entries, _ = targeted_training_entries(enzyme_combined, enzyme_targets, 5044)
    store = RecordStore(enzyme_combined, shard_root)
    cases = load_validation(val_panel, enzyme_combined, store, entries)
    assert len(cases) == 128
    if args.smoke:
        cases = cases[:2]
        ar_ref = {k: mean(r[k] for r in ar_rows[:2]) for k in ar_rows[0]}
    else:
        ar_ref = peer_ar

    validation = [(case, tuple(x.cpu() for x in blind_encode(model, gpu(case.features)))) for case in cases]
    pairs = torch.triu_indices(10, 10, 1, device=DEVICE)

    base_configs = (
        {"0.29_0.24": (0.29, 0.24), "0.18_0.29": (0.18, 0.29), "0.12_0.36": (0.12, 0.36)}
        if args.smoke
        else {f"{a:.2f}_{b:.2f}": (a, b) for a in BASE_GRID for b in BASE_GRID}
    )
    expanded_only_configs = (
        {"0.08_0.36": (0.08, 0.36), "0.12_0.45": (0.12, 0.45)}
        if args.smoke
        else {
            f"{a:.2f}_{b:.2f}": (a, b)
            for a in EXPANDED_GRID
            for b in EXPANDED_GRID
            if f"{a:.2f}_{b:.2f}" not in base_configs
        }
    )

    out = args.out.resolve()
    base_seed = int(protocol["base_seed"])
    locks = {}

    for mode in MODES:
        candidates = discover_candidates(out, mode, args.candidates)
        print(
            json.dumps(
                {
                    "event": "calibrate_start",
                    "mode": mode,
                    "candidates": [c["tag"] for c in candidates],
                    "base_grid_size": len(base_configs),
                }
            ),
            flush=True,
        )

        base_rows = []
        for cand in candidates:
            scores = evaluate_grid_for_candidate(
                model, mode, cand, validation, base_configs, base_seed, pairs
            )
            base_rows.extend(summarize_candidate_rows(scores, ar_ref, cand, base_configs, "base_6x6"))

        base_selected, base_feasible = select_best_row(base_rows)
        hit_boundary = (
            base_selected["inside"] in (min(BASE_GRID), max(BASE_GRID))
            or base_selected["outside"] in (min(BASE_GRID), max(BASE_GRID))
        )
        need_expand = (not args.no_expand) and (not base_selected["within_one_pp"] or hit_boundary)

        expanded_rows = []
        if need_expand:
            print(
                json.dumps(
                    {
                        "event": "calibrate_expand_tier",
                        "mode": mode,
                        "reason": "no_feasible_in_6x6" if not base_selected["within_one_pp"] else "boundary_hit",
                        "extra_grid_size": len(expanded_only_configs),
                    }
                ),
                flush=True,
            )
            for cand in candidates:
                scores = evaluate_grid_for_candidate(
                    model, mode, cand, validation, expanded_only_configs, base_seed, pairs
                )
                expanded_rows.extend(
                    summarize_candidate_rows(scores, ar_ref, cand, expanded_only_configs, "expanded_tier")
                )

        all_rows = base_rows + expanded_rows
        final_selected, all_feasible = select_best_row(all_rows)

        # Two-extra-seed stability check on close top candidates
        if all_feasible:
            top_rec = all_feasible[0]["pocket_recovery"]
            close = [r for r in all_feasible if (top_rec - r["pocket_recovery"]) * 100.0 <= 0.5][:5]
        else:
            close = sorted(
                all_rows, key=lambda r: (r["max_absolute_gap_pp"], r["sum_absolute_gaps_pp"])
            )[:3]

        by_cand = {c["sha256"]: c for c in candidates}
        seed_checks = []
        for row in close:
            cand = by_cand[row["weight_sha256"]]
            cfg_single = {row["name"]: (row["inside"], row["outside"])}
            per_seed = [
                {
                    "seed_base": base_seed,
                    "pocket_recovery": row["pocket_recovery"],
                    "chain_recovery": row["chain_recovery"],
                    "pocket_diversity": row["pocket_diversity"],
                    "chain_diversity": row["chain_diversity"],
                    "max_absolute_gap_pp": row["max_absolute_gap_pp"],
                    "within_one_pp": row["within_one_pp"],
                }
            ]
            for offset in EXTRA_SEED_OFFSETS:
                s_scores = evaluate_grid_for_candidate(
                    model, mode, cand, validation, cfg_single, base_seed + offset, pairs
                )
                s_row = summarize_candidate_rows(s_scores, ar_ref, cand, cfg_single, row["tier"])[0]
                per_seed.append(
                    {
                        "seed_base": base_seed + offset,
                        "pocket_recovery": s_row["pocket_recovery"],
                        "chain_recovery": s_row["chain_recovery"],
                        "pocket_diversity": s_row["pocket_diversity"],
                        "chain_diversity": s_row["chain_diversity"],
                        "max_absolute_gap_pp": s_row["max_absolute_gap_pp"],
                        "within_one_pp": s_row["within_one_pp"],
                    }
                )
            seed_checks.append(
                {
                    "candidate_tag": row["candidate_tag"],
                    "checkpoint": row["checkpoint"],
                    "name": row["name"],
                    "inside": row["inside"],
                    "outside": row["outside"],
                    "tier": row["tier"],
                    "mean_pocket_recovery_3seeds": mean(x["pocket_recovery"] for x in per_seed),
                    "mean_max_gap_pp_3seeds": mean(x["max_absolute_gap_pp"] for x in per_seed),
                    "all_3seeds_within_one_pp": all(x["within_one_pp"] for x in per_seed),
                    "per_seed": per_seed,
                }
            )

        best_fixed_path = out / f"{mode}_best.pt"
        fixed_row = next(
            (
                r
                for r in base_rows
                if r["name"] == "0.29_0.24" and r["weight_sha256"] == digest(best_fixed_path)
            ),
            None,
        )

        cal_doc = {
            "mode": mode,
            "validation_structures": len(validation),
            "official_ligandmpnn_reference": ar_ref,
            "selection_rule": "Maximize validation pocket_recovery within <=1.0 pp absolute diversity gap on both chain and pocket; fallback to smallest max_absolute_gap_pp.",
            "base_6x6_selected": base_selected,
            "expanded_triggered": need_expand,
            "final_selected": final_selected,
            "fixed_0.29_0.24_on_best": fixed_row,
            "three_seed_stability_check": seed_checks,
            "base_6x6_feasible_count": len(base_feasible),
            "all_feasible_count": len(all_feasible),
            "all_candidates": all_rows,
        }
        dump(out / f"calibration_{mode}.json", cal_doc)

        locks[mode] = {
            "calibrated": final_selected,
            "base_6x6_selected": base_selected,
            "fixed": {
                "checkpoint": best_fixed_path.name,
                "weight_sha256": digest(best_fixed_path),
                "name": "0.29_0.24",
                "inside": FIXED_TEMPS[0],
                "outside": FIXED_TEMPS[1],
            },
        }
        print(
            json.dumps(
                {
                    "event": "calibrate_done",
                    "mode": mode,
                    "selected_ckpt": final_selected["checkpoint"],
                    "selected_temp": final_selected["name"],
                    "tier": final_selected["tier"],
                    "pocket_recovery": round(final_selected["pocket_recovery"], 5),
                    "max_gap_pp": round(final_selected["max_absolute_gap_pp"], 3),
                    "within_one_pp": final_selected["within_one_pp"],
                }
            ),
            flush=True,
        )

    dump(
        out / "temperature_lock.json",
        {
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "smoke": bool(args.smoke),
            "locks": locks,
        },
    )


@torch.inference_mode()
def run_score(args):
    t0 = time.monotonic()
    ds_dir = args.dataset.resolve()
    ds_meta = read(ds_dir / "dataset.json")
    config = read(PEER / "configs/resident_benchmark.json")
    out = args.out.resolve()
    lock_doc = read(out / "temperature_lock.json")["locks"]

    encoder_weights = Path(ds_meta["shared_readonly_assets"]["official_ligandmpnn_weights"])
    model = build_model(DEVICE).eval()
    model.ligandmpnn.load_state_dict(
        torch.load(encoder_weights, map_location="cpu", weights_only=True)["model_state_dict"]
    )

    all_cases = list(enumerate(rows_for_panel(config)))
    assert len(all_cases) == 140
    if args.smoke:
        cases = [
            next(c for c in all_cases if c[1][0]["test_group"] == "enzyme"),
            next(c for c in all_cases if c[1][0]["test_group"] == "nonenzyme"),
        ]
    else:
        cases = all_cases

    inputs = []
    encode_timings = {}
    for orig_idx, (row, folder, ref) in cases:
        path = folder / row["npz_name"]
        mapping_path = folder / "alignment.json"
        if digest(path) != row["e18_input_sha256"] or digest(mapping_path) != row["alignment_sha256"]:
            raise ValueError(f"Frozen test input mismatch: {row['key']}")
        mapping = read(mapping_path)
        if mapping["residue_ids"] != ref["residue_ids"]:
            raise ValueError(f"Target alignment differs: {row['key']}")
        f = structure_to_feature_dict(load_record(path), DEVICE)
        assert f["S"].eq(AA.index("G")).all()
        chain_label = mapping["input_chain_order"].index(mapping["target_chain"])
        idx = (f["chain_labels"][0] == chain_label).nonzero().flatten()
        assert idx.numel() == len(mapping["input_residue_ids"]) == len(ref["residue_ids"])
        torch.cuda.synchronize()
        te0 = time.perf_counter()
        enc = model.ligandmpnn.encode(f)
        torch.cuda.synchronize()
        encode_timings[row["key"]] = round(time.perf_counter() - te0, 6)
        inputs.append((orig_idx, row, ref, idx, f, enc))

    e18_cfg = config["models"]["e18"]
    arms = [
        ("quota_calibrated", "quota", out / lock_doc["quota"]["calibrated"]["checkpoint"], lock_doc["quota"]["calibrated"]),
        ("legacy_calibrated", "legacy", out / lock_doc["legacy"]["calibrated"]["checkpoint"], lock_doc["legacy"]["calibrated"]),
        ("quota_fixed", "quota", out / lock_doc["quota"]["fixed"]["checkpoint"], lock_doc["quota"]["fixed"]),
        ("legacy_fixed", "legacy", out / lock_doc["legacy"]["fixed"]["checkpoint"], lock_doc["legacy"]["fixed"]),
        (
            "archived_e18_replay",
            "legacy",
            Path(e18_cfg["checkpoint"]["server_path"]),
            {
                "inside": e18_cfg["inside_temperature"],
                "outside": e18_cfg["outside_temperature"],
                "weight_sha256": e18_cfg["checkpoint"]["sha256"],
            },
        ),
    ]

    rows = {}
    sample_timings = defaultdict(dict)
    pairs = np.triu_indices(10, k=1)

    for arm_name, decoder, weight_path, lock in arms:
        assert digest(weight_path) == lock["weight_sha256"], f"Weight SHA mismatch for {arm_name}"
        model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
        model.eval()
        for orig_idx, row, ref, idx, f, enc in inputs:
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            tokens_gpu = draw(model, f, enc, decoder, SEED_BASE + orig_idx, lock["inside"], lock["outside"])
            torch.cuda.synchronize()
            sample_timings[arm_name][row["key"]] = round(time.perf_counter() - ts0, 6)

            tokens = tokens_gpu[:, idx].cpu().numpy()
            if not np.all((tokens >= 0) & (tokens < 20)):
                raise ValueError(f"{row['key']}: unfilled target residue in {arm_name}")
            seqs = ["".join(AA[t] for t in s) for s in tokens]
            key = row["key"]
            pred = {"key": key, "residue_ids": ref["residue_ids"], "sequences": seqs}
            values = score_panel({key: ref}, {arm_name: {key: pred}}, 10)["cases"][0]["models"][arm_name]
            values["chain_diversity"] = float((tokens[pairs[0]] != tokens[pairs[1]]).mean())
            rec = rows.setdefault(
                key, {"group": row["test_group"], "family": row["family_id"], "metrics": {}}
            )
            rec["metrics"][arm_name] = values

    # Attach archived baselines (single-stage e18, official ligandmpnn, two-stage quota & legacy)
    peer_scores = read(PEER / "results/scores.json")
    two_stage_scores = read(TWO_STAGE_RESULTS / "scores.json")["cases"]

    for group in ("enzyme", "nonenzyme"):
        for r in peer_scores[group]["cases"]:
            key = r["key"]
            if key in rows:
                rows[key]["metrics"]["archived_e18"] = r["models"]["e18"]
                rows[key]["metrics"]["official_ligandmpnn"] = r["models"]["ligandmpnn"]
                rows[key]["metrics"]["two_stage_quota"] = two_stage_scores[key]["metrics"]["quota"]
                rows[key]["metrics"]["two_stage_legacy"] = two_stage_scores[key]["metrics"]["legacy"]
                # Verify replay exactness
                assert rows[key]["metrics"]["archived_e18_replay"] == rows[key]["metrics"]["archived_e18"]

    summary = {}
    paired_vs_two_stage = {}
    paired_quota_vs_legacy = {}
    metric_keys = ("pocket_recovery", "chain_recovery", "pocket_diversity", "chain_diversity")

    for group in sorted({r["group"] for r in rows.values()}):
        g_keys = [k for k, r in rows.items() if r["group"] == group]
        arm_names = list(rows[g_keys[0]]["metrics"].keys())
        summary[group] = {
            m: {k: median(rows[key]["metrics"][m][k] for key in g_keys) for k in metric_keys}
            for m in arm_names
        }
        paired_vs_two_stage[group] = {}
        for arm_a, ref_b in (
            ("quota_calibrated", "two_stage_quota"),
            ("legacy_calibrated", "two_stage_legacy"),
            ("quota_fixed", "two_stage_quota"),
            ("legacy_fixed", "two_stage_legacy"),
        ):
            paired_vs_two_stage[group][arm_a] = {}
            for k in metric_keys:
                before = [rows[key]["metrics"][ref_b][k] for key in g_keys]
                after = [rows[key]["metrics"][arm_a][k] for key in g_keys]
                deltas = [(a - b) * 100.0 for a, b in zip(after, before)]
                paired_vs_two_stage[group][arm_a][k] = {
                    "two_stage_median": median(before),
                    "mixed_median": median(after),
                    "diff_in_medians_pp": (median(after) - median(before)) * 100.0,
                    "paired_mean_pp": mean(deltas),
                    "paired_median_pp": median(deltas),
                    "improved": sum(d > 0 for d in deltas),
                    "unchanged": sum(d == 0 for d in deltas),
                    "declined": sum(d < 0 for d in deltas),
                }
        paired_quota_vs_legacy[group] = {}
        for tag, a_name, b_name in (
            ("calibrated", "quota_calibrated", "legacy_calibrated"),
            ("fixed", "quota_fixed", "legacy_fixed"),
        ):
            paired_quota_vs_legacy[group][tag] = {}
            for k in metric_keys:
                qa = [rows[key]["metrics"][a_name][k] for key in g_keys]
                lb = [rows[key]["metrics"][b_name][k] for key in g_keys]
                deltas = [(a - b) * 100.0 for a, b in zip(qa, lb)]
                paired_quota_vs_legacy[group][tag][k] = {
                    "quota_median": median(qa),
                    "legacy_median": median(lb),
                    "diff_in_medians_pp": (median(qa) - median(lb)) * 100.0,
                    "paired_mean_pp": mean(deltas),
                    "paired_median_pp": median(deltas),
                    "quota_higher": sum(d > 0 for d in deltas),
                    "tied": sum(d == 0 for d in deltas),
                    "legacy_higher": sum(d < 0 for d in deltas),
                }

    dump(
        out / "scores.json",
        {
            "smoke": bool(args.smoke),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "medians": summary,
            "cases": rows,
        },
    )
    dump(
        out / "paired_comparison.json",
        {
            "mixed_vs_two_stage": paired_vs_two_stage,
            "quota_vs_legacy_within_mixed": paired_quota_vs_legacy,
        },
    )
    dump(
        out / "timings.json",
        {
            "device": torch.cuda.get_device_name(DEVICE),
            "encode_seconds_mean": round(mean(encode_timings.values()), 6),
            "encode_seconds_total": round(sum(encode_timings.values()), 4),
            "sample_seconds_mean": {
                arm: round(mean(v.values()), 6) for arm, v in sample_timings.items()
            },
            "sample_seconds_total": {
                arm: round(sum(v.values()), 4) for arm, v in sample_timings.items()
            },
            "per_structure_encode_seconds": encode_timings,
            "per_structure_sample_seconds": dict(sample_timings),
        },
    )
    print(
        json.dumps(
            {
                "event": "score_complete",
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "medians": summary,
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "score"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/data_raid/yxhuang/ligandchorus_planA_dataset_20261129"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidates", type=str, default="auto")
    parser.add_argument("--no-expand", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.phase == "calibrate":
        run_calibrate(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
