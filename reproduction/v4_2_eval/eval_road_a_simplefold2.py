#!/usr/bin/env python3
"""Road A dual-referee True-Holo evaluation companion using SimpleFold2-850M.

Provides the second heterogeneous 3D all-atom folding referee alongside
Protenix-Mini-ISM v0.5.0 (`eval_base_road_a.py`). SimpleFold2-850M uses a pure
Flow-Matching Transformer denoiser (no Pairformer / triangle attention) with
fused ESMC-6B + Profluent E1-600M embeddings (zero ESM-2 3B / ESM3 overlap).

Modes:
  - wt:      Audit WT single-sequence True-Holo coverage on General-93 / WT74.
  - eval:    Fold & score K=2 designed sequences per enzyme using SimpleFold2-850M.
  - compare: Pairwise dual-referee comparison (Protenix vs SimpleFold2) on identical
             enzymes, reporting raw denominators, WT_both intersection, and 20k
             paired bootstrap 95% CIs without blending cross-referee confidences.

Blind-65 is never referenced.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ligandchorus.evaluation import paired_bootstrap_ci

CHAIN_IDS = [chr(ord("A") + i) for i in range(26)]
RATE_METRICS = ("pass_tm08", "pass_pktg2", "pass_lig3", "pass_phys_strict")
CONT_METRICS = ("scTM", "scRMSD", "pkt_global", "pkt_local", "ligC")
HIGHER_IS_BETTER = {
    "pass_tm08": True,
    "pass_pktg2": True,
    "pass_lig3": True,
    "pass_phys_strict": True,
    "scTM": True,
    "scRMSD": False,
    "pkt_global": False,
    "pkt_local": False,
    "ligC": False,
}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def protenix_entry_to_of3_query(entry: dict) -> dict:
    """Convert a verified Protenix input entry into SimpleFold2 / OpenFold3 query schema."""
    seqs = entry.get("sequences")
    if not isinstance(seqs, list) or not seqs:
        raise ValueError(f"Expected non-empty 'sequences' list in entry {entry.get('name')!r}")
    if len(seqs) > len(CHAIN_IDS):
        raise ValueError(f"Too many entities ({len(seqs)}) for single-letter chain IDs in {entry.get('name')!r}")

    chains: list[dict] = []
    for ci, ent in enumerate(seqs):
        cid = CHAIN_IDS[ci]
        if "proteinChain" in ent:
            seq = ent["proteinChain"]["sequence"]
            if not isinstance(seq, str) or not seq:
                raise ValueError(f"Empty protein sequence at index {ci} in {entry.get('name')!r}")
            chains.append({"molecule_type": "protein", "chain_ids": [cid], "sequence": seq})
        elif "ligand" in ent:
            raw_lig = str(ent["ligand"]["ligand"])
            ccd = raw_lig[4:] if raw_lig.startswith("CCD_") else raw_lig
            if not ccd:
                raise ValueError(f"Empty ligand CCD code at index {ci} in {entry.get('name')!r}")
            chains.append({"molecule_type": "ligand", "chain_ids": [cid], "ccd_codes": [ccd]})
        elif "ion" in ent:
            ion = str(ent["ion"]["ion"])
            if not ion:
                raise ValueError(f"Empty ion code at index {ci} in {entry.get('name')!r}")
            chains.append({"molecule_type": "ligand", "chain_ids": [cid], "ccd_codes": [ion]})
        else:
            raise ValueError(f"Unsupported entity keys {sorted(ent.keys())} at index {ci} in {entry.get('name')!r}")
    return {"chains": chains}


def kabsch_align_coords(
    coords_pred: np.ndarray,
    coords_true: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Align predicted coordinates onto target via Kabsch SVD and compute RMSD & Zhang-Skolnick TM."""
    P = np.asarray(coords_pred, dtype=np.float64)
    Q = np.asarray(coords_true, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or P.shape[0] == 0:
        raise ValueError(f"Expected matching non-empty [L, 3] arrays, got {P.shape} and {Q.shape}")
    t_p = P.mean(axis=0)
    t_q = Q.mean(axis=0)
    Pc = P - t_p
    Qc = Q - t_q
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ U.T
    P_al = Pc @ R.T + t_q
    diff = np.linalg.norm(P_al - Q, axis=-1)
    rmsd = float(np.sqrt(np.mean(diff ** 2)))
    L = P.shape[0]
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15) ** (1.0 / 3.0)) - 1.8)
    tm = float(np.mean(1.0 / (1.0 + (diff / d0) ** 2)))
    return P_al, R, t_p, t_q, rmsd, tm


def parse_cif_ca_and_ligand(cif_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract chain-0 C-alpha coordinates and all non-chain-0 heavy atoms from a predicted CIF/PDB."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    ca_coords: list[list[float]] = []
    lig_coords: list[list[float]] = []
    for idx_ch, ch in enumerate(model):
        for res in ch:
            if idx_ch == 0:
                if "CA" in res:
                    pos = res["CA"][0].pos
                    ca_coords.append([pos.x, pos.y, pos.z])
            else:
                for atom in res:
                    if atom.element.name != "H":
                        lig_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return (
        np.asarray(ca_coords, dtype=np.float64).reshape(-1, 3),
        np.asarray(lig_coords, dtype=np.float64).reshape(-1, 3),
    )


def score_structure_against_native(
    pred_ca: np.ndarray,
    pred_lig: np.ndarray,
    nat_ca: np.ndarray,
    pkt_idx: list[int],
    nat_y: np.ndarray,
) -> dict:
    """Compute exact True-Holo geometry metrics and PhysHoloPass gates for one predicted structure."""
    P = np.asarray(pred_ca, dtype=np.float64)
    Q = np.asarray(nat_ca, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or len(P) == 0:
        raise ValueError(f"CA length/shape mismatch: pred={P.shape} vs native={Q.shape}")
    lig_p = np.asarray(pred_lig, dtype=np.float64).reshape(-1, 3)
    lig_q = np.asarray(nat_y, dtype=np.float64).reshape(-1, 3)

    ca_al, R, t_p, t_q, sc_rmsd, sc_tm = kabsch_align_coords(P, Q)
    valid_pkt = [int(i) for i in pkt_idx if 0 <= int(i) < len(Q)]
    if not valid_pkt:
        raise ValueError("No valid pocket residue indices for scoring")

    pkt_g = float(np.sqrt(np.mean(np.sum((ca_al[valid_pkt] - Q[valid_pkt]) ** 2, axis=-1))))
    if len(valid_pkt) >= 4:
        _, _, _, _, pkt_l, _ = kabsch_align_coords(P[valid_pkt], Q[valid_pkt])
    else:
        pkt_l = pkt_g

    lig_c: float | None = None
    if len(lig_p) > 0 and len(lig_q) > 0:
        lig_al = (lig_p - t_p) @ R.T + t_q
        lig_c = round(float(np.linalg.norm(lig_al.mean(axis=0) - lig_q.mean(axis=0))), 3)

    pass_tm08 = bool(sc_tm >= 0.80)
    pass_pktg2 = bool(pass_tm08 and pkt_g <= 2.0)
    pass_lig3 = bool(pass_tm08 and lig_c is not None and lig_c <= 3.0)
    pass_phys = bool(pass_pktg2 and pass_lig3)
    return {
        "n_lig_atoms": int(len(lig_p)),
        "scTM": round(sc_tm, 4),
        "scRMSD": round(sc_rmsd, 3),
        "pkt_global": round(pkt_g, 3),
        "pkt_local": round(pkt_l, 3),
        "ligC": lig_c,
        "pass_tm08": pass_tm08,
        "pass_pktg2": pass_pktg2,
        "pass_lig3": pass_lig3,
        "pass_phys_strict": pass_phys,
    }


def find_simplefold2_cif(pred_root: Path, query_name: str, seed: int = 42) -> Path | None:
    """Locate predicted CIF for a SimpleFold2 query under the standard output layout."""
    exact = pred_root / query_name / f"seed_{seed}" / f"{query_name}_seed_{seed}_sample_0.cif"
    if exact.is_file():
        return exact
    qdir = pred_root / query_name
    if qdir.is_dir():
        for pat in ("*sample_0*.cif", "*.cif"):
            hits = sorted(qdir.rglob(pat))
            if hits:
                return hits[0]
    return None


def _extract_metric_map(summary: dict, metric: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in summary.get("per_enzyme", []):
        k = row.get("key")
        val = row.get(metric)
        if k is None or val is None:
            continue
        out[str(k)] = float(val)
    return out


def _classify_dual_verdict(metric: str, res_ptx: dict | None, res_sf2: dict | None) -> str:
    if res_ptx is None or res_sf2 is None:
        return "single_referee_only"
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    p_sig = bool(res_ptx["sig_p05"])
    s_sig = bool(res_sf2["sig_p05"])
    p_dir = sign * float(res_ptx["mean_delta"])
    s_dir = sign * float(res_sf2["mean_delta"])
    if p_sig and s_sig:
        if p_dir > 0 and s_dir > 0:
            return "consistent_improve"
        if p_dir < 0 and s_dir < 0:
            return "consistent_regress"
        return "referee_disagreement"
    if (p_sig and s_dir < 0 and p_dir > 0) or (s_sig and p_dir < 0 and s_dir > 0):
        return "referee_disagreement"
    if (p_sig and p_dir < 0 and s_dir > 0) or (s_sig and s_dir < 0 and p_dir > 0):
        return "referee_disagreement"
    if p_sig or s_sig:
        return "single_referee_only"
    return "neutral"


def _compute_subset_comparison(
    subset_keys: list[str],
    ptx_a: dict,
    ptx_b: dict,
    sf2_a: dict,
    sf2_b: dict,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    if not subset_keys:
        return {"n": 0, "metrics": {}, "per_enzyme_agreement": {}}

    metrics_out: dict[str, Any] = {}
    for metric in (*RATE_METRICS, *CONT_METRICS):
        pa = _extract_metric_map(ptx_a, metric)
        pb = _extract_metric_map(ptx_b, metric)
        sa = _extract_metric_map(sf2_a, metric)
        sb = _extract_metric_map(sf2_b, metric)
        valid_keys = [k for k in subset_keys if k in pa and k in pb and k in sa and k in sb]
        if not valid_keys:
            continue
        p_arr_a = [pa[k] for k in valid_keys]
        p_arr_b = [pb[k] for k in valid_keys]
        s_arr_a = [sa[k] for k in valid_keys]
        s_arr_b = [sb[k] for k in valid_keys]
        res_ptx = paired_bootstrap_ci(p_arr_b, p_arr_a, n_boot=n_boot, seed=seed)
        res_sf2 = paired_bootstrap_ci(s_arr_b, s_arr_a, n_boot=n_boot, seed=seed)
        metrics_out[metric] = {
            "n": len(valid_keys),
            "protenix_mini_ism": {
                "mean_a": round(float(np.mean(p_arr_a)), 4),
                "mean_b": round(float(np.mean(p_arr_b)), 4),
                **res_ptx,
            },
            "simplefold2_850m": {
                "mean_a": round(float(np.mean(s_arr_a)), 4),
                "mean_b": round(float(np.mean(s_arr_b)), 4),
                **res_sf2,
            },
            "verdict": _classify_dual_verdict(metric, res_ptx, res_sf2),
        }

    # Per-enzyme directional agreement (without blending confidence scores).
    agreement: dict[str, dict[str, int]] = {}
    for metric in ("pass_phys_strict", "pkt_global", "scTM"):
        pa = _extract_metric_map(ptx_a, metric)
        pb = _extract_metric_map(ptx_b, metric)
        sa = _extract_metric_map(sf2_a, metric)
        sb = _extract_metric_map(sf2_b, metric)
        same_dir = opp_dir = both_tie = one_tie = 0
        for k in subset_keys:
            if k not in pa or k not in pb or k not in sa or k not in sb:
                continue
            dp = pb[k] - pa[k]
            ds = sb[k] - sa[k]
            pt = abs(dp) <= 1e-9
            st = abs(ds) <= 1e-9
            if pt and st:
                both_tie += 1
            elif pt or st:
                one_tie += 1
            elif (dp > 0 and ds > 0) or (dp < 0 and ds < 0):
                same_dir += 1
            else:
                opp_dir += 1
        agreement[metric] = {
            "same_direction": same_dir,
            "opposite_direction": opp_dir,
            "one_tie": one_tie,
            "both_tie": both_tie,
        }

    return {"n": len(subset_keys), "metrics": metrics_out, "per_enzyme_agreement": agreement}


def compare_dual_referee(
    ptx_a: dict,
    ptx_b: dict,
    sf2_a: dict,
    sf2_b: dict,
    *,
    wt_sf2_keys: set[str] | None = None,
    n_boot: int = 20000,
    seed: int = 20261219,
) -> dict:
    """Compare model B minus model A independently under Protenix-Mini-ISM and SimpleFold2-850M."""
    keys_ptx = {str(r["key"]) for r in ptx_a.get("per_enzyme", [])} & {str(r["key"]) for r in ptx_b.get("per_enzyme", [])}
    keys_sf2 = {str(r["key"]) for r in sf2_a.get("per_enzyme", [])} & {str(r["key"]) for r in sf2_b.get("per_enzyme", [])}
    common_all = sorted(keys_ptx & keys_sf2)
    out: dict[str, Any] = {
        "model_a": ptx_a.get("model_key", "model_a"),
        "model_b": ptx_b.get("model_key", "model_b"),
        "n_boot": n_boot,
        "seed": seed,
        "confidence_blending": False,
        "coverage": {
            "n_ptx_common": len(keys_ptx),
            "n_sf2_common": len(keys_sf2),
            "n_common_all": len(common_all),
        },
        "common_all": _compute_subset_comparison(
            common_all, ptx_a, ptx_b, sf2_a, sf2_b, n_boot=n_boot, seed=seed
        ),
    }
    if wt_sf2_keys is not None:
        wt_both = sorted(k for k in common_all if k in wt_sf2_keys)
        out["coverage"]["n_wt_sf2"] = len(wt_sf2_keys)
        out["coverage"]["n_wt_both"] = len(wt_both)
        out["wt_both"] = _compute_subset_comparison(
            wt_both, ptx_a, ptx_b, sf2_a, sf2_b, n_boot=n_boot, seed=seed
        )
    return out


def render_comparison_markdown(report: dict) -> str:
    lines = [
        f"# 双裁判三维复折配对复核：{report['model_b']} vs {report['model_a']}",
        "",
        f"- Bootstrap：`{report['n_boot']}` 次，种子 `{report['seed']}`；不混合跨模型置信度（`confidence_blending=False`）。",
        f"- 共同可评：`n_common_all = {report['coverage']['n_common_all']}`"
        + (
            f"；双裁判 WT 可折交集：`n_wt_both = {report['coverage']['n_wt_both']} / {report['coverage']['n_common_all']}`"
            if "n_wt_both" in report["coverage"]
            else ""
        )
        + "。",
        "",
    ]
    for section, title in (("common_all", "全共同集合（common_all）"), ("wt_both", "双裁判 WT 交集（wt_both）")):
        sub = report.get(section)
        if not sub or sub["n"] == 0:
            continue
        lines.extend([
            f"## {title}（n={sub['n']}）",
            "",
            "| 指标 | Protenix Δ (B−A) | Protenix 95% CI | SimpleFold2 Δ (B−A) | SimpleFold2 95% CI | 判定 |",
            "|---|---:|---:|---:|---:|:---:|",
        ])
        for metric, mdata in sub["metrics"].items():
            p = mdata["protenix_mini_ism"]
            s = mdata["simplefold2_850m"]
            lines.append(
                f"| `{metric}` | `{p['mean_delta']:+.4f}` | `[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]` "
                f"| `{s['mean_delta']:+.4f}` | `[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]` | `{mdata['verdict']}` |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_simplefold2_predict(
    queries: dict[str, dict],
    work_dir: Path,
    pred_out: Path,
    *,
    sf2_bin: str,
    model_dir: str,
    esmc_dir: str,
    e1_dir: str,
    cache_dir: str,
    num_samples: int,
    seed: int,
    chunk_size: int = 32,
) -> dict:
    """Invoke SimpleFold2-850M in strict zero-MSA single-sequence mode in resumable chunks."""
    pred_out.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if not queries:
        return {"skipped": True, "n_queries": 0}
    seeds_str = ",".join(str(seed + i) for i in range(max(1, num_samples)))
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    if cache_dir:
        env["SIMPLEFOLD2_CACHE"] = cache_dir

    items = list(queries.items())
    step = max(1, int(chunk_size))
    total_wall = 0.0
    peak_vram: float | None = None
    n_chunks = (len(items) + step - 1) // step
    for ci in range(n_chunks):
        chunk = dict(items[ci * step : (ci + 1) * step])
        in_json = work_dir / f"simplefold2_inputs_c{ci:03d}.json"
        write_json(in_json, {"queries": chunk})
        cmd = [
            sf2_bin, "predict",
            "--input", str(in_json),
            "--model", model_dir,
            "--esmc", esmc_dir,
            "--e1", e1_dir,
            "--msa-mode", "single",
            "--offload-plm",
            "--seeds", seeds_str,
            "--out", str(pred_out),
        ]
        t0 = time.monotonic()
        rc = subprocess.run(cmd, env=env, cwd=str(work_dir), check=False).returncode
        dt = time.monotonic() - t0
        total_wall += dt
        print(f"  [SimpleFold2] {work_dir.name} chunk {ci + 1}/{n_chunks}: {len(chunk)} queries rc={rc} in {dt:.1f}s", flush=True)
        if rc != 0:
            raise RuntimeError(f"SimpleFold2 failed rc={rc} in {work_dir} chunk {ci + 1}/{n_chunks}")
        meta_path = pred_out / "run_metadata.json"
        if meta_path.is_file():
            pv = json.loads(meta_path.read_text(encoding="utf-8")).get("peak_gpu_memory_gib")
            if isinstance(pv, (int, float)):
                peak_vram = max(peak_vram, float(pv)) if peak_vram is not None else float(pv)
    return {"wall_s": round(total_wall, 2), "n_chunks": n_chunks, "peak_gpu_memory_gib": peak_vram}


def _load_native_bundle(cfg: dict, keys_override: list[str] | None, old_wt_inputs: Path, rare_wt_inputs: Path):
    from ligandchorus.data import load_record

    protocol = cfg["protocol"]
    if keys_override:
        eval_keys = keys_override
    else:
        eval_keys = []
        for line in Path(protocol["road_a_keys"]).read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                eval_keys.append(line.split("\t")[0])

    rows = {r["key"]: r for r in load_jsonl(Path(protocol["general93_panel"]))}
    refs = {r["key"]: r for r in load_jsonl(Path(protocol["general93_refs"]))}
    old_inputs = {j["name"]: j for j in json.loads(old_wt_inputs.read_text(encoding="utf-8"))} if old_wt_inputs.is_file() else {}
    rare_inputs = {j["name"]: j for j in json.loads(rare_wt_inputs.read_text(encoding="utf-8"))} if rare_wt_inputs.is_file() else {}

    base_inputs: dict[str, dict] = {}
    native: dict[str, tuple[np.ndarray, list[int], np.ndarray, str, str]] = {}
    for k in eval_keys:
        if k in old_inputs:
            base_inputs[k] = old_inputs[k]
        elif k in rare_inputs:
            base_inputs[k] = rare_inputs[k]
        else:
            raise KeyError(f"No verified WT input found for {k}")
        r = rows[k]
        rec = load_record(Path(r["e18_input_path"]))
        cl = int(r.get("target_chain_label", 0))
        ch_idx = np.flatnonzero(np.asarray(rec["chain_labels"], dtype=np.int64) == cl)
        nat_ca = np.asarray(rec["X"], dtype=np.float64)[ch_idx, 1, :]
        nat_y = np.asarray(rec["Y"], dtype=np.float64)
        if "Y_m" in rec:
            nat_y = nat_y[np.asarray(rec["Y_m"], dtype=np.float64) > 0.5]
        ref = refs[k]
        if len(nat_ca) != len(ref["native_sequence"]):
            raise ValueError(f"{k}: target chain CA {len(nat_ca)} != ref sequence {len(ref['native_sequence'])}")
        pkt_idx = [int(p) for p in ref["pocket_positions"] if 0 <= int(p) < len(nat_ca)]
        native[k] = (nat_ca, pkt_idx, nat_y, str(r["modality"]), str(ref["native_sequence"]))
    return eval_keys, base_inputs, native, rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Road A SimpleFold2-850M second referee CLI")
    ap.add_argument("--mode", choices=["wt", "eval", "compare"], required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--models", default="all")
    ap.add_argument("--keys-file", type=Path, default=None)
    ap.add_argument("--old-wt-inputs", type=Path, default=Path(os.environ.get("ROAD_A_OLD_WT_INPUTS", "")))
    ap.add_argument("--rare-wt-inputs", type=Path, default=Path(os.environ.get("ROAD_A_RARE_WT_INPUTS", "")))
    ap.add_argument("--sf2-bin", default=os.environ.get("SIMPLEFOLD2_BIN", "simplefold2"))
    ap.add_argument("--model-dir", default=os.environ.get("SIMPLEFOLD2_MODEL", ""))
    ap.add_argument("--esmc-dir", default=os.environ.get("SIMPLEFOLD2_ESMC", ""))
    ap.add_argument("--e1-dir", default=os.environ.get("SIMPLEFOLD2_E1", ""))
    ap.add_argument("--cache-dir", default=os.environ.get("SIMPLEFOLD2_CACHE", ""))
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--out-root", type=Path, default=None, help="Override cfg['out_root'] (e.g. M5.1 eval dir)")
    ap.add_argument("--seq-json", type=Path, default=None, help="Explicit General-93 sequence JSON for single-model eval")
    # compare mode args
    ap.add_argument("--ptx-a", type=Path, default=None)
    ap.add_argument("--ptx-b", type=Path, default=None)
    ap.add_argument("--sf2-a", type=Path, default=None)
    ap.add_argument("--sf2-b", type=Path, default=None)
    ap.add_argument("--wt-audit", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--boot-seed", type=int, default=20261219)
    args = ap.parse_args()

    if args.mode == "compare":
        for flag in (args.ptx_a, args.ptx_b, args.sf2_a, args.sf2_b):
            if flag is None or not flag.is_file():
                raise FileNotFoundError(f"compare mode requires valid --ptx-a/--ptx-b/--sf2-a/--sf2-b, got {flag}")
        wt_keys = None
        if args.wt_audit and args.wt_audit.is_file():
            wt_keys = set(json.loads(args.wt_audit.read_text(encoding="utf-8")).get("wt_foldable_keys", []))
        report = compare_dual_referee(
            json.loads(args.ptx_a.read_text(encoding="utf-8")),
            json.loads(args.ptx_b.read_text(encoding="utf-8")),
            json.loads(args.sf2_a.read_text(encoding="utf-8")),
            json.loads(args.sf2_b.read_text(encoding="utf-8")),
            wt_sf2_keys=wt_keys,
            n_boot=args.n_boot,
            seed=args.boot_seed,
        )
        md = render_comparison_markdown(report)
        if args.out_json:
            write_json(args.out_json, report)
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md, encoding="utf-8")
        print(md)
        return

    if args.config is None or not args.config.is_file():
        raise FileNotFoundError(f"Valid --config is required for mode={args.mode}")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_root = args.out_root if args.out_root is not None else Path(cfg["out_root"])
    sf2_root = out_root / "road_a_simplefold2"
    sf2_root.mkdir(parents=True, exist_ok=True)
    keys_override = None
    if args.keys_file and args.keys_file.is_file():
        keys_override = [ln.strip().split("\t")[0] for ln in args.keys_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("pdb_id")]
    eval_keys, base_inputs, native, rows = _load_native_bundle(cfg, keys_override, args.old_wt_inputs, args.rare_wt_inputs)

    if args.mode == "wt":
        pred_out = sf2_root / "wt_preds"
        todo: dict[str, dict] = {}
        for k in eval_keys:
            if find_simplefold2_cif(pred_out, k, args.seed) is None:
                entry = json.loads(json.dumps(base_inputs[k]))
                entry["sequences"][0]["proteinChain"]["sequence"] = native[k][4]
                todo[k] = protenix_entry_to_of3_query(entry)
        run_meta = run_simplefold2_predict(
            todo, sf2_root / "wt_work", pred_out,
            sf2_bin=args.sf2_bin, model_dir=args.model_dir, esmc_dir=args.esmc_dir,
            e1_dir=args.e1_dir, cache_dir=args.cache_dir, num_samples=args.num_samples,
            seed=args.seed, chunk_size=args.chunk_size,
        )
        per_enzyme = []
        foldable = []
        for k in eval_keys:
            cif = find_simplefold2_cif(pred_out, k, args.seed)
            if cif is None:
                per_enzyme.append({"key": k, "status": "missing"})
                continue
            nat_ca, pkt_idx, nat_y, modality, _ = native[k]
            ca_p, lig_p = parse_cif_ca_and_ligand(cif)
            sc = score_structure_against_native(ca_p, lig_p, nat_ca, pkt_idx, nat_y)
            if sc["pass_tm08"]:
                foldable.append(k)
            per_enzyme.append({"key": k, "status": "ok", "modality": modality, **sc})
        ok = [x for x in per_enzyme if x["status"] == "ok"]
        summary = {
            "referee": "simplefold2_850m",
            "n_total": len(eval_keys),
            "n_ok": len(ok),
            "n_missing_ligand_atoms": sum(x["n_lig_atoms"] == 0 for x in ok),
            "n_wt_foldable": len(foldable),
            "wt_foldable_keys": sorted(foldable),
            "mean_scTM": round(statistics.mean(x["scTM"] for x in ok), 4) if ok else None,
            "n_phys_strict": sum(x["pass_phys_strict"] for x in ok),
            "run_meta": run_meta,
            "per_enzyme": per_enzyme,
        }
        write_json(sf2_root / "wt_audit_summary.json", summary)
        print(f"[SF2 WT] n_ok={summary['n_ok']}/{summary['n_total']} foldable={len(foldable)} phys={summary['n_phys_strict']} lig0={summary['n_missing_ligand_atoms']}", flush=True)
        return

    # mode == "eval"
    protocol = cfg["protocol"]
    fold_k = int(protocol["road_a_fold_k"])
    model_keys = list(cfg["models"]) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
    if args.seq_json is not None and len(model_keys) != 1:
        raise ValueError("--seq-json can only be used with a single --models key")
    for mkey in model_keys:
        mcfg = cfg["models"].get(mkey, {"display_name": mkey, "external": False})
        external = bool(mcfg.get("external"))
        if args.seq_json is not None:
            seq_path = args.seq_json
        else:
            seq_path = (
                out_root / "external_baselines" / mkey / "general93" / "sequences" / f"{mkey}.json"
                if external else out_root / "sequences_general93" / f"{mkey}.json"
            )
        if not seq_path.is_file():
            raise FileNotFoundError(f"Sequence file missing: {seq_path}")
        seq_by_key = {e["key"]: e["sequences"] for e in json.loads(seq_path.read_text(encoding="utf-8"))["entries"]}
        mdir = sf2_root / mkey
        pred_out = mdir / "preds"
        todo = {}
        for k in eval_keys:
            seqs = seq_by_key[k][:fold_k]
            if len(seqs) != fold_k:
                raise ValueError(f"{mkey}/{k}: expected {fold_k} sequences, got {len(seqs)}")
            for si, seq in enumerate(seqs):
                qn = f"{k}__s{si}"
                if find_simplefold2_cif(pred_out, qn, args.seed) is None:
                    entry = json.loads(json.dumps(base_inputs[k]))
                    entry["sequences"][0]["proteinChain"]["sequence"] = seq
                    todo[qn] = protenix_entry_to_of3_query(entry)
        run_meta = run_simplefold2_predict(
            todo, mdir / "work", pred_out,
            sf2_bin=args.sf2_bin, model_dir=args.model_dir, esmc_dir=args.esmc_dir,
            e1_dir=args.e1_dir, cache_dir=args.cache_dir, num_samples=args.num_samples,
            seed=args.seed, chunk_size=args.chunk_size,
        )
        per_enzyme = []
        n_lig0 = 0
        for k in eval_keys:
            nat_ca, pkt_idx, nat_y, modality, _ = native[k]
            sm = []
            for si in range(fold_k):
                cif = find_simplefold2_cif(pred_out, f"{k}__s{si}", args.seed)
                if cif is None:
                    continue
                ca_p, lig_p = parse_cif_ca_and_ligand(cif)
                sc = score_structure_against_native(ca_p, lig_p, nat_ca, pkt_idx, nat_y)
                if sc["n_lig_atoms"] == 0:
                    n_lig0 += 1
                sc["sample_idx"] = si
                sm.append(sc)
            if len(sm) != fold_k:
                raise RuntimeError(f"{mkey}/{k}: only {len(sm)}/{fold_k} SimpleFold2 structures scored")
            agg: dict[str, Any] = {}
            for mk in ("scTM", "scRMSD", "pkt_global", "pkt_local"):
                agg[mk] = round(statistics.mean(float(x[mk]) for x in sm), 4)
            ligvals = [float(x["ligC"]) for x in sm if x["ligC"] is not None]
            agg["ligC"] = round(statistics.mean(ligvals), 3) if ligvals else None
            for mk in RATE_METRICS:
                agg[mk] = round(100.0 * statistics.mean(float(bool(x[mk])) for x in sm), 2)
            per_enzyme.append({"key": k, "modality": modality, "source_subset": rows[k].get("test_subset"), **agg, "candidates": sm})
        summary = {
            "model_key": mkey,
            "display_name": mcfg["display_name"],
            "referee": "simplefold2_850m",
            "panel": "RoadA-WT74" if len(per_enzyme) == 74 else f"RoadA-{len(per_enzyme)}",
            "n": len(per_enzyme),
            "n_missing_ligand_atoms": n_lig0,
            "protocol": {"fold_k": fold_k, "num_samples": args.num_samples, "seed": args.seed, "msa_mode": "single", "offload_plm": True},
            "run_meta": run_meta,
        }
        for mk in CONT_METRICS:
            vals = [float(e[mk]) for e in per_enzyme if e.get(mk) is not None]
            summary[f"mean_{mk}"] = round(statistics.mean(vals), 4) if vals else None
        for mk in RATE_METRICS:
            summary[f"{mk}_pct"] = round(statistics.mean(float(e[mk]) for e in per_enzyme), 2)
        summary["per_enzyme"] = per_enzyme
        write_json(mdir / "road_a_simplefold2_summary.json", summary)
        print(
            f"[SF2 DONE] {mkey}: n={summary['n']} lig0={n_lig0} scTM={summary['mean_scTM']:.4f} "
            f"pktG={summary['mean_pkt_global']:.3f} ligC={summary['mean_ligC']} physStrict={summary['pass_phys_strict_pct']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
