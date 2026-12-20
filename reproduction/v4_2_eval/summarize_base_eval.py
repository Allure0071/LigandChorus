#!/usr/bin/env python3
"""Aggregate the common base-model evaluation campaign into JSON/Markdown/CSV tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

DEFAULT_ROOT = Path("/data_raid2/lyzhao/base_eval_v41_20261219")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fam_eq5(f: dict) -> float:
    return statistics.mean(
        statistics.mean(float(bool(r["passed"])) for r in s["trajectory_audit"])
        for s in f["samples"]
    )


def fam_majority(f: dict) -> float:
    return statistics.mean(float(sum(bool(r["passed"]) for r in s["trajectory_audit"]) >= 3) for s in f["samples"])


def clean_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = load(path)
    per = data.get("per_enzyme", [])
    if len(per) != 64 or any(len(f.get("samples", [])) != 4 for f in per):
        return None
    return {
        "n": len(per),
        "equal5_pct": round(100.0 * statistics.mean(fam_eq5(f) for f in per), 2),
        "majority_pct": round(100.0 * statistics.mean(fam_majority(f) for f in per), 2),
        "per_family_equal5": {f["key"]: round(100.0 * fam_eq5(f), 2) for f in per},
    }


def fmt(v, suffix="") -> str:
    return "—" if v is None else f"{v}{suffix}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--config", type=Path, default=Path("/data_raid2/lyzhao/projects/LigandChorus/configs/base_eval_models.json"))
    args = ap.parse_args()
    root = args.out_root
    cfg = load(args.config)
    out = {"eval_version": cfg["eval_version"], "models": {}}
    for key, mcfg in cfg["models"].items():
        external = bool(mcfg.get("external"))
        row = {"model_key": key, "display_name": mcfg["display_name"], "ckpt_sha256": mcfg.get("sha256", "external"), "ckpt": mcfg.get("ckpt", "external"), "external": external}
        calp = root / "calibration" / f"{key}.json"
        if calp.is_file():
            cal = load(calp)
            if cal.get("selected"):
                sel = cal["selected"]
                row["calibration"] = {
                    "preset_name": sel["preset_name"], "inside": sel["cfg"]["inside"], "outside": sel["cfg"]["outside"],
                    "feasible": sel["feasible"], "n_evals": sel["n_evals"], **sel["metrics"],
                }
        gp = root / "sequences_general93" / f"{key}.json"
        if external:
            gp = root / "external_baselines" / key / "general93" / "sequences" / f"{key}.json"
        if gp.is_file():
            s = load(gp)["summary"]
            if external:
                es = load(gp)["entries"]
                s = {"n": len(es), "pocket_recovery_mean_pct": round(100*statistics.mean(e["pocket_recovery"] for e in es),2), "chain_recovery_mean_pct": round(100*statistics.mean(e["chain_recovery"] for e in es),2), "pocket_diversity_mean_pct": round(100*statistics.mean(e["pocket_diversity"] for e in es),2), "chain_diversity_mean_pct": round(100*statistics.mean(e["chain_diversity"] for e in es),2), "by_group": {}}
            row["general93"] = {k: s[k] for k in ("n", "pocket_recovery_mean_pct", "chain_recovery_mean_pct", "pocket_diversity_mean_pct", "chain_diversity_mean_pct", "by_group")}
        np = root / "sequences_nonenzyme60" / f"{key}.json"
        if external:
            np = root / "external_baselines" / key / "nonenzyme60" / "sequences" / f"{key}.json"
        if np.is_file():
            s = load(np)["summary"]
            if external:
                es = load(np)["entries"]; fam = {}
                for e in es: fam.setdefault(e["family_id"], []).append(e)
                s = {"n": len(es), "n_families": len(fam), "pocket_recovery_mean_pct": round(100*statistics.mean(e["pocket_recovery"] for e in es),2), "chain_recovery_mean_pct": round(100*statistics.mean(e["chain_recovery"] for e in es),2), "pocket_diversity_mean_pct": round(100*statistics.mean(e["pocket_diversity"] for e in es),2), "chain_diversity_mean_pct": round(100*statistics.mean(e["chain_diversity"] for e in es),2), "family_macro_pocket_recovery_mean_pct": round(100*statistics.mean(statistics.mean(e["pocket_recovery"] for e in v) for v in fam.values()),2), "family_macro_chain_recovery_mean_pct": round(100*statistics.mean(statistics.mean(e["chain_recovery"] for e in v) for v in fam.values()),2)}
            row["nonenzyme60_v41"] = {k: s[k] for k in ("n", "n_families", "pocket_recovery_mean_pct", "chain_recovery_mean_pct", "pocket_diversity_mean_pct", "chain_diversity_mean_pct", "family_macro_pocket_recovery_mean_pct", "family_macro_chain_recovery_mean_pct")}
        rp = root / "road_a_wt74" / key / "road_a_wt74_summary.json"
        if rp.is_file():
            r = load(rp)
            row["road_a_wt74"] = {k: r[k] for k in r if k.startswith("mean_") or k.endswith("_pct") or k in ("n", "subset_composition", "protocol")}
            source_map = {}
            for line in Path(cfg["protocol"]["road_a_keys"]).read_text(encoding="utf-8").splitlines()[1:]:
                if line.strip():
                    pdb_id, src_group, _, _ = line.split("\t")
                    source_map[pdb_id] = src_group
            by_src = {}
            for grp in ("Dev-81", "Rare-12"):
                rows = [e for e in r["per_enzyme"] if source_map.get(e["key"]) == grp]
                if rows:
                    gm = {"n": len(rows)}
                    for mk in ("scTM", "scRMSD", "pkt_global", "pkt_local", "ligC", "ipTM", "pass_phys_strict"):
                        vals = [float(e[mk]) for e in rows if e.get(mk) is not None]
                        gm[mk] = round(statistics.mean(vals), 4) if vals else None
                    by_src[grp] = gm
            row["road_a_wt74"]["by_source_subset"] = by_src
        sp = root / "road_a_simplefold2" / key / "road_a_simplefold2_summary.json"
        if sp.is_file():
            sr = load(sp)
            row["road_a_simplefold2"] = {
                k: sr[k] for k in sr if k.startswith("mean_") or k.endswith("_pct") or k in ("n", "n_missing_ligand_atoms", "panel", "protocol", "referee")
            }
        for mode in ("locked", "unlocked"):
            cp = root / "clean64" / "scored_64" / f"{key}__{mode}.json"
            if external:
                cp = root / "external_clean64" / "scored_64" / f"{key}__{mode}.json"
            cm = clean_metrics(cp)
            if cm:
                row[f"clean64_{mode}"] = {"n": cm["n"], "equal5_pct": cm["equal5_pct"], "majority_pct": cm["majority_pct"]}
        out["models"][key] = row
    (root / "eval_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    has_sf2 = any("road_a_simplefold2" in r for r in out["models"].values())
    headers = ["model", "T_in/out", "Val pkt/chn", "G93 pkt/chn/div", "NonEnz60 famPkt/allPkt", "WT74 scTM/scRMSD/ligC", "WT74 physStrict"]
    if has_sf2:
        headers.append("SF2 scTM/physStrict")
    headers.append("Clean64 eq5 L/U")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for key, r in out["models"].items():
        cal = r.get("calibration", {})
        g = r.get("general93", {})
        ne = r.get("nonenzyme60_v41", {})
        ra = r.get("road_a_wt74", {})
        sf2 = r.get("road_a_simplefold2", {})
        cl = r.get("clean64_locked", {})
        cu = r.get("clean64_unlocked", {})
        cells = [
            r["display_name"],
            f"{cal.get('inside','—')}/{cal.get('outside','—')}" if cal else "—",
            f"{cal.get('pkt_rec','—')}/{cal.get('chn_rec','—')}" if cal else "—",
            f"{g.get('pocket_recovery_mean_pct','—')}/{g.get('chain_recovery_mean_pct','—')}/{g.get('pocket_diversity_mean_pct','—')}·{g.get('chain_diversity_mean_pct','—')}" if g else "—",
            f"{ne.get('family_macro_pocket_recovery_mean_pct','—')}/{ne.get('pocket_recovery_mean_pct','—')}" if ne else "—",
            f"{ra.get('mean_scTM','—')}/{ra.get('mean_scRMSD','—')}/{ra.get('mean_ligC','—')}" if ra else "—",
            fmt(ra.get("pass_phys_strict_pct"), "%") if ra else "—",
        ]
        if has_sf2:
            cells.append(f"{sf2.get('mean_scTM','—')}/{fmt(sf2.get('pass_phys_strict_pct'),'%')}" if sf2 else "—")
        cells.append(f"{fmt(cl.get('equal5_pct'),'%')}/{fmt(cu.get('equal5_pct'),'%')}")
        lines.append("| " + " | ".join(cells) + " |")
    (root / "eval_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # Simple paired differences vs V4.1 Base when both per-family Clean64 arrays exist.
    base = out["models"].get("v41_base", {})
    for key, r in out["models"].items():
        if key == "v41_base":
            continue
        cp_new = root / "clean64" / "scored_64" / f"{key}__locked.json"
        cp_base = root / "clean64" / "scored_64" / "v41_base__locked.json"
        if cp_new.is_file() and cp_base.is_file():
            a = {f["key"]: fam_eq5(f) for f in load(cp_new)["per_enzyme"]}
            b = {f["key"]: fam_eq5(f) for f in load(cp_base)["per_enzyme"]}
            common = sorted(set(a) & set(b))
            if common:
                print(f"[CLEAN64] {key} - v41_base locked eq5 mean diff = {100*statistics.mean(a[k]-b[k] for k in common):+.2f} pp (n={len(common)})")


if __name__ == "__main__":
    main()
