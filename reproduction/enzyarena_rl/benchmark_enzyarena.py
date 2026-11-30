#!/usr/bin/env python3
"""Evaluate individual models and consensus reward combinations on EnzyArena.

Compares:
1. All 20 individual models from EnzyArena (Zeng et al., bioRxiv/JCIM 2026)
   across 25 independent mutagenesis datasets (and optionally 414 database datasets).
2. CatIF-RL-style kinetics consensus (DLKcat + UniKP + CataPro) vs
   EnzyArena-grounded consensus reward strategies:
   - Consensus Zero-Shot (ESM-1v + SaProt; ESM-1v + SaProt + GEMME)
   - Consensus Zero-Shot + Hinge Stability Gate (ESM-1v + SaProt + ThermoMPNN)
3. Reports Fisher-z pooled Spearman r, median Spearman r, positive dataset count,
   and Top-20% precision of identifying above-median beneficial mutants.
"""

import argparse
import ast
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from ligandchorus.rl_rewards import ConsensusRankAggregator, StabilityGate, rank_percentiles

csv.field_size_limit(100_000_000)

# Physical sign convention: +1 means higher raw score = better enzyme activity (higher kcat/kk, lower Km)
# Verified directly on EnzyArena primary CSVs.
FLIP_FOR_ACTIVITY_KCAT_KK = {"Rasp", "RaSP", "ThermoMPNN", "FoldX", "Pythia", "VESPA", "SMINA", "Boltz-2", "DSDP"}
FLIP_FOR_ACTIVITY_KM = {"DDGun", "GEMME", "ESM1V", "SaProt", "ProSST", "PSICHIC", "DynamicBind", "UniKP", "EITLEM-Kinetics", "CataPro", "CatPred"}

MODEL_GROUPS = [
    ("Zero-shot Fitness", ["ESM1V", "VESPA", "GEMME", "SaProt", "ProSST"]),
    ("Stability", ["ThermoMPNN", "Rasp", "Pythia", "DDGun", "FoldX"]),
    ("Kinetics", ["EITLEM-Kinetics", "CataPro", "UniKP", "DLKcat", "CatPred"]),
    ("Binding Affinity", ["DSDP", "PSICHIC", "SMINA", "DynamicBind", "Boltz-2"]),
]


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or len(x) != len(y):
        return float("nan")
    rx = rank_percentiles(x)
    ry = rank_percentiles(y)
    mx, my = float(rx.mean()), float(ry.mean())
    dx = rx - mx
    dy = ry - my
    denom = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
    if denom == 0.0:
        return float("nan")
    return float((dx * dy).sum() / denom)


def fisher_z_pooled(rs: list[float], ns: list[int]) -> float:
    zs = [math.atanh(max(min(r, 0.999999), -0.999999)) for r in rs]
    ws = [max(n - 3, 1) for n in ns]
    return float(math.tanh(sum(w * z for w, z in zip(ws, zs)) / sum(ws)))


def top_frac_beneficial_precision(scores: np.ndarray, activity: np.ndarray, top_frac: float = 0.2) -> float:
    """Fraction of top-scoring candidates that exceed the dataset median activity (higher activity = better)."""
    n = len(scores)
    k = max(1, int(math.ceil(n * top_frac)))
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    thresh = float(np.median(activity))
    return float((activity[top_idx] > thresh).mean())


def kind_of(flag: str) -> str:
    if flag.endswith("_kcat"):
        return "kcat"
    if flag.endswith("_km"):
        return "km"
    return "kk"


def extract_oriented_scores(row: dict, model: str, kind: str) -> np.ndarray | None:
    """Return model scores oriented so that HIGHER = HIGHER catalytic performance."""
    if model in ("UniKP", "EITLEM-Kinetics", "CataPro"):
        col = f"{model}_Kcat_Km_Kcat/Km"
        if not row.get(col):
            return None
        arr = ast.literal_eval(row[col])
        idx = {"kcat": 0, "km": 1, "kk": 2}[kind]
        vals = np.asarray([float(x[idx]) for x in arr], dtype=np.float64)
    elif model == "CatPred":
        if kind == "kk" or not row.get("CatPred_Kcat_Km"):
            return None
        arr = ast.literal_eval(row["CatPred_Kcat_Km"])
        idx = {"kcat": 0, "km": 1}[kind]
        vals = np.asarray([float(x[idx]) for x in arr], dtype=np.float64)
    elif model == "DLKcat":
        if kind != "kcat" or not row.get("DLKcat_Kcat"):
            return None
        vals = np.asarray([float(x) for x in ast.literal_eval(row["DLKcat_Kcat"])], dtype=np.float64)
    else:
        col = model if model in row else ("RaSP" if model == "Rasp" else model)
        if not row.get(col):
            return None
        vals = np.asarray([float(x) for x in ast.literal_eval(row[col])], dtype=np.float64)

    # Orient so higher score always means better catalytic activity (higher kcat / kcat/Km, lower Km)
    if kind in ("kcat", "kk"):
        if model in FLIP_FOR_ACTIVITY_KCAT_KK:
            vals = -vals
    else:
        # For Km, target y will also be negated (-Km = tighter binding = better)
        # Models where higher raw score = better fitness/stability/binding already align with -Km
        if model in ("Rasp", "RaSP", "ThermoMPNN", "FoldX", "Pythia", "VESPA", "SMINA", "Boltz-2", "DSDP"):
            vals = -vals
        elif model in ("UniKP", "EITLEM-Kinetics", "CataPro", "CatPred"):
            # Kinetic Km predictor predicts Km directly; negate so higher = lower Km = better
            vals = -vals
    return vals


def evaluate_csv(csv_path: Path) -> dict:
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    individual_results = []
    for group_name, models in MODEL_GROUPS:
        for model in models:
            rs, ns, precs = [], [], []
            for row in rows:
                kind = kind_of(row["flag"])
                y_raw = np.asarray([float(x) for x in ast.literal_eval(row["Value"])], dtype=np.float64)
                y_act = -y_raw if kind == "km" else y_raw
                s = extract_oriented_scores(row, model, kind)
                if s is None or len(s) != len(y_act) or len(y_act) < 4:
                    continue
                r = spearman_rho(s, y_act)
                if math.isnan(r):
                    continue
                rs.append(r)
                ns.append(len(y_act))
                precs.append(top_frac_beneficial_precision(s, y_act, top_frac=0.2))
            if rs:
                individual_results.append({
                    "category": group_name,
                    "model": model,
                    "n_datasets": len(rs),
                    "fisher_z": round(fisher_z_pooled(rs, ns), 4),
                    "median_rho": round(statistics.median(rs), 4),
                    "positive_datasets": f"{sum(v > 0 for v in rs)}/{len(rs)}",
                    "top20_precision_mean": round(statistics.mean(precs), 4),
                })

    # Evaluate reward consensus strategies directly on the same datasets
    consensus_specs = [
        ("CatIF-RL Kinetics Consensus (UniKP+CataPro+DLKcat)", ["UniKP", "CataPro", "DLKcat"], None, False),
        ("Kinetics + Stability (CataPro+EITLEM+ThermoMPNN)", ["CataPro", "EITLEM-Kinetics", "ThermoMPNN"], None, False),
        ("Zero-Shot Pair (ESM1V+SaProt)", ["ESM1V", "SaProt"], {"ESM1V": 0.5, "SaProt": 0.5}, False),
        ("Zero-Shot Triad (ESM1V+SaProt+GEMME)", ["ESM1V", "SaProt", "GEMME"], None, False),
        ("Zero-Shot Full-5 Consensus", ["ESM1V", "VESPA", "GEMME", "SaProt", "ProSST"], None, False),
        ("Proposed Reward Core (ESM1V+SaProt + Hinge ThermoMPNN)", ["ESM1V", "SaProt"], {"ESM1V": 0.5, "SaProt": 0.5}, True),
        ("Proposed Reward Full (ESM1V+SaProt+GEMME + Hinge ThermoMPNN)", ["ESM1V", "SaProt", "GEMME"], None, True),
    ]

    gate = StabilityGate(floor=-1.5, soft_scale=1.5, min_gate=0.1)
    consensus_results = []
    for label, members, weights, use_hinge_thermo in consensus_specs:
        agg = ConsensusRankAggregator(weights)
        rs, ns, precs = [], [], []
        for row in rows:
            kind = kind_of(row["flag"])
            y_raw = np.asarray([float(x) for x in ast.literal_eval(row["Value"])], dtype=np.float64)
            y_act = -y_raw if kind == "km" else y_raw
            avail = {}
            for m in members:
                s = extract_oriented_scores(row, m, kind)
                if s is not None and len(s) == len(y_act):
                    avail[m] = s
            if not avail:
                continue
            combined = agg.aggregate(avail)
            if use_hinge_thermo:
                # ThermoMPNN raw is ddG (lower=more stable), oriented score is -ddG (higher=more stable)
                stab = extract_oriented_scores(row, "ThermoMPNN", kind)
                if stab is not None and len(stab) == len(y_act):
                    # Standardize relative to dataset median so floor=-1.5 catches severely destabilizing outliers
                    stab_rel = stab - float(np.median(stab))
                    combined = gate(stab_rel) * combined
            r = spearman_rho(combined, y_act)
            if math.isnan(r):
                continue
            rs.append(r)
            ns.append(len(y_act))
            precs.append(top_frac_beneficial_precision(combined, y_act, top_frac=0.2))
        if rs:
            consensus_results.append({
                "strategy": label,
                "n_datasets": len(rs),
                "fisher_z": round(fisher_z_pooled(rs, ns), 4),
                "median_rho": round(statistics.median(rs), 4),
                "positive_datasets": f"{sum(v > 0 for v in rs)}/{len(rs)}",
                "top20_precision_mean": round(statistics.mean(precs), 4),
            })

    return {
        "csv": str(csv_path.name),
        "total_datasets": len(rows),
        "individual_models": individual_results,
        "consensus_strategies": consensus_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers-csv", type=Path, required=True)
    parser.add_argument("--brenda-csv", type=Path)
    parser.add_argument("--sabio-csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {"independent_papers": evaluate_csv(args.papers_csv)}
    if args.brenda_csv and args.brenda_csv.is_file():
        report["brenda"] = evaluate_csv(args.brenda_csv)
    if args.sabio_csv and args.sabio_csv.is_file():
        report["sabio_rk"] = evaluate_csv(args.sabio_csv)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Independent 25 Mutagenesis Datasets: Consensus Strategies ===")
    for row in report["independent_papers"]["consensus_strategies"]:
        print(
            f"  {row['strategy']:60s} | Fisher-z={row['fisher_z']:+.4f} | "
            f"med_rho={row['median_rho']:+.4f} | pos={row['positive_datasets']:5s} | "
            f"Top20%_Prec={row['top20_precision_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
